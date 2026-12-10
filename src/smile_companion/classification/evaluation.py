"""多任务分类运行：数据划分、评估推理与产物读取。"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from daisy.dataset.disk_dataset import DiskDataset
from daisy.model.multihead import MultiHeadModel
from daisy.multitask_classification import ClassificationMetric, TaskPredictions, calculate_multihead_metrics
from daisy.task import assert_multitask_label_range, feed
from daisy.training import Trainer
from daisy.typing import VectorI64
from daisy.util import save_json, to_2tuple
from daisy.util.data import Prefetcher, make_dataloader
from daisy.util.transform import get_rectangle_val_transform

from . import feeders  # noqa: F401
from .config import MultiTaskClassificationConfig
from .method import create_multihead_model


@dataclass(frozen=True, slots=True)
class ClassificationPredictions:
	files: list[Path]
	tasks: dict[str, TaskPredictions]
	num_classes: dict[str, int]

	def metrics(self, metrics: Sequence[ClassificationMetric], indices: VectorI64 | None = None) -> dict[str, dict[str, float]]:
		"""各任务的分类指标。"""
		tasks = self.tasks
		if indices is not None:
			tasks = {
				name: TaskPredictions(p.targets[indices], p.predictions[indices], p.probabilities[indices] if p.probabilities is not None else None)
				for name, p in tasks.items()
			}
		return calculate_multihead_metrics(tasks, self.num_classes, metrics)

	@classmethod
	def load(cls, path: Path, num_classes: dict[str, int]) -> 'ClassificationPredictions':
		"""读取保存的概率与标签，恢复与推理相同的预测对象。"""
		with np.load(path) as arrays:
			files = [Path(str(p)) for p in arrays['files']]
			tasks = {}
			for name in num_classes:
				probabilities = torch.from_numpy(arrays[f'probs_{name}'])
				tasks[name] = TaskPredictions(torch.from_numpy(arrays[f'label_{name}']), probabilities.argmax(dim=1), probabilities)
		return cls(files, tasks, dict(num_classes))

	def save(self, path: Path) -> None:
		"""逐图像预测概率（原类别顺序）与标签，供配对 bootstrap 等离线分析。"""
		arrays = {
			'files': np.array([str(p) for p in self.files]),
			**{f'probs_{t}': p.probabilities.numpy() for t, p in self.tasks.items() if p.probabilities is not None},
			**{f'label_{t}': p.targets.numpy() for t, p in self.tasks.items()},
		}
		np.savez(path, **arrays)  # ty: ignore[invalid-argument-type]


@dataclass
class MultiTaskClassificationRun:
	"""多任务分类运行；训练时由任务构建并挂上训练中的模型，离线分析时由 open_run 构建。

	模型、数据与产物在首次访问时加载；离线分析时 model 为 best_model.pth 严格加载的 eager 模型。
	"""

	run_dir: Path
	config: MultiTaskClassificationConfig
	device: torch.device

	@property
	def num_classes(self) -> dict[str, int]:
		"""按配置中的目标顺序选择的分类头。"""
		targets = self.config.targets
		return {name: self.config.model.num_classes[name] for name in targets} if targets is not None else dict(self.config.model.num_classes)

	@cached_property
	def datasets(self) -> dict[str, DiskDataset]:
		"""按训练 seed 构建数据划分，只保留目标标签，训练集按 train_ratio 取前缀。"""
		datasets = feed(self.config.dataset, seed=self.config.training.seed)
		if 'train' not in datasets or 'val' not in datasets:
			raise ValueError("Multi-task classification requires 'train' and 'val' dataset splits")
		assert_multitask_label_range(datasets, self.config.model.num_classes)
		targets = self.config.targets
		if targets is not None:
			datasets = {
				split: DiskDataset(
					dataset.file_paths,
					[{name: label[name] for name in targets} for label in cast(list[dict[str, int]], dataset.labels)],
					dataset.transform,
					backend=dataset.backend,
				)
				for split, dataset in datasets.items()
			}
		if self.config.train_ratio < 1.0:
			count = int(len(datasets['train']) * self.config.train_ratio)
			if count == 0:
				raise ValueError(f'train_ratio {self.config.train_ratio} resulted in 0 training samples')
			datasets['train'] = datasets['train'].subset(list(range(count)))
		return datasets

	@cached_property
	def model(self) -> MultiHeadModel:
		model = create_multihead_model(self.config.model, self.num_classes)
		model.load_state_dict(torch.load(self.run_dir / 'best_model.pth', map_location='cpu', weights_only=True), strict=True)
		return model.to(self.device).eval()

	@cached_property
	def trainer(self) -> Trainer:
		"""推理用 Trainer。"""
		return Trainer(model=self.model, device=self.device, use_amp=self.config.training.use_amp)

	@cached_property
	def test_metrics(self) -> dict[str, dict[str, float]]:
		"""test_metrics.json：各任务与 average 的测试指标。"""
		return json.loads((self.run_dir / 'test_metrics.json').read_text(encoding='utf-8'))

	@cached_property
	def test_predictions(self) -> ClassificationPredictions:
		"""读取测试预测，复用推理返回的指标接口。"""
		return ClassificationPredictions.load(self.run_dir / 'test_predictions.npz', self.num_classes)

	@cached_property
	def log(self) -> pd.DataFrame:
		"""训练日志 CSV（每个 epoch 一行）。"""
		(log_file,) = sorted((self.run_dir / 'logs').glob('*.csv'))
		return pd.read_csv(log_file)

	@cached_property
	def best_epoch(self) -> pd.Series:
		"""按运行的选模指标及方向取得最早的最佳 epoch 记录。"""
		values = self.log[f'val/{self.config.evaluation.watch_metric}'].to_numpy()
		index = {'min': values.argmin, 'max': values.argmax}[self.config.evaluation.watch_mode]()
		return self.log.iloc[int(index)]

	def loader(self, split: str = 'test', *, batch_size: int | None = None, num_workers: int | None = None) -> Prefetcher:
		"""按划分顺序产出数据，并在独立副本上使用矩形输入与归一化的评估变换。"""
		dataset = self.datasets[split]
		transform = self.config.training.transform
		dataset = DiskDataset(
			dataset.file_paths,
			dataset.labels,
			get_rectangle_val_transform(input_size=self.config.model.img_size, mean=transform.mean, std=transform.std),
			backend=dataset.backend,
		)
		_, workers = to_2tuple(self.config.training.num_workers)
		return make_dataloader(
			dataset,
			batch_size if batch_size is not None else self.config.training.batch_size,
			self.device,
			shuffle=False,
			drop_last=False,
			num_workers=num_workers if num_workers is not None else workers,
		)

	def predict(self, split: str = 'test', *, batch_size: int | None = None, num_workers: int | None = None) -> ClassificationPredictions:
		"""一次前向收集各任务概率、标签与类别预测。"""
		model = self.model
		loader = self.loader(split, batch_size=batch_size, num_workers=num_workers)

		def predict(batch: tuple[torch.Tensor, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
			outputs = model(batch[0])
			return {**{f'probs_{t}': logits.float().softmax(dim=1) for t, logits in outputs.items()}, **{f'label_{t}': batch[1][t] for t in outputs}}

		collected = self.trainer.inference(loader, predict)
		tasks = {
			t: TaskPredictions(collected[f'label_{t}'], collected[f'probs_{t}'].argmax(dim=1), collected[f'probs_{t}']) for t in model.num_classes
		}
		dataset = cast(DiskDataset, cast(DataLoader, loader.loader).dataset)
		return ClassificationPredictions(list(dataset.file_paths), tasks, dict(model.num_classes))

	def evaluate(self, split: str, output_dir: Path, *, num_workers: int | None = None) -> dict[str, dict[str, float]]:
		"""推理 split，计算 evaluation.test_metrics 的各任务指标与任务平均 average，写入 output_dir 的 test_metrics.json 与 test_predictions.npz。"""
		predictions = self.predict(split, num_workers=num_workers)
		metric_names = self.config.evaluation.test_metrics
		metrics = predictions.metrics(metric_names)
		metrics['average'] = {m: sum(metrics[t][m] for t in self.num_classes) / len(self.num_classes) for m in metric_names}
		save_json(output_dir / 'test_metrics.json', metrics)
		predictions.save(output_dir / 'test_predictions.npz')
		return metrics
