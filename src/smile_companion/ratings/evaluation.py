"""评分实验推理收集、多维度指标计算（任务内评估与离线分析共用）与已完成运行的分析视图。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import Literal

import icontract
import numpy as np
import torch
from torch import Tensor

from daisy.metrics import emd_score, grouped_regression_scores, js_divergence, label_histogram, qwk_score
from daisy.task import load_task_config
from daisy.training.trainer import Trainer
from daisy.typing import GenericDataLoader, MatrixI64, NDArrayF64, VectorF64, VectorI64

from .config import RATER_NAMES, SOURCES, FitRatingsConfig, RatingsConfig
from .method import RatingsModel, load_ratings_model
from .feeders import RatingsData, image_rows, load_ratings, make_eval_loader, rater_indices

SCALE: VectorF64 = np.arange(1, 6, dtype=np.float64)


@icontract.ensure(lambda model, result: 'probs' not in result or result['probs'].shape == (result['pred_mean'].shape[0], len(model.rater_names), 5))
@icontract.ensure(lambda result: result['pred_mean'].ndim == 1)
def collect_predictions(model: RatingsModel, trainer: Trainer, loader: GenericDataLoader) -> dict[str, NDArrayF64]:
	"""单次推理收集预测：pred_mean (N,)；多头目标另含 probs (N, R, 5)。"""

	def predict_fn(batch: tuple[Tensor, dict[str, Tensor]]) -> dict[str, Tensor]:
		return model.ratings.evaluation_outputs(model(batch[0]))

	collected = trainer.inference(loader, predict_fn)
	arrays = {k: v.numpy().astype(np.float64) for k, v in collected.items()}
	if 'probs' in arrays:
		arrays['pred_mean'] = (arrays['probs'] @ SCALE).mean(axis=1)
	return arrays


def score_metrics(pred: VectorF64, true: VectorF64, sources: VectorI64) -> dict[str, float]:
	"""均分指标：全体与各数据集的 PC / ICC(A,1) / MAE / RMSE，以及数据集内 PC、ICC 的平均。"""
	return grouped_regression_scores(true, pred, sources, SOURCES)


@icontract.require(lambda ratings: ratings.min() >= 1 and ratings.max() <= 5, '评分须为 1–5')
@icontract.require(lambda probs, ratings: ratings.ndim == 2 and probs.shape == ratings.shape + (5,))
@icontract.ensure(lambda result: 0 <= result['avg_mae'] <= 4 and 0 <= result['avg_acc'] <= 1)
def rater_metrics(probs: NDArrayF64, ratings: MatrixI64) -> dict[str, float]:
	"""逐评分者离散预测指标（MAE、准确率、二次加权 kappa）及其平均；probs 为 (N, R, 5)，ratings 为 (N, R) 的 1–5 分。"""
	disc = probs.argmax(axis=-1) + 1
	return {
		'avg_mae': float(np.abs(disc - ratings).mean()),
		'avg_acc': float((disc == ratings).mean()),
		'avg_qwk': float(np.mean([qwk_score(ratings[:, j] - 1, disc[:, j] - 1, 5) for j in range(ratings.shape[1])])),
	}


@icontract.require(lambda ratings: ratings.min() >= 1 and ratings.max() <= 5, '评分须为 1–5')
@icontract.require(lambda probs, ratings: ratings.ndim == 2 and probs.shape == ratings.shape + (5,))
def distribution_metrics(probs: NDArrayF64, ratings: MatrixI64) -> dict[str, float]:
	"""评分分布指标：预测分布（各评分者分布的平均）与实际评分直方图的 EMD、JS 散度，以及预测与实际分歧度（标准差）的相关。"""
	pred = probs.mean(axis=1)
	true = label_histogram(ratings - 1, 5)
	pred_mu = pred @ SCALE
	pred_sd = np.sqrt(((SCALE[None] - pred_mu[:, None]) ** 2 * pred).sum(axis=1))
	return {
		'emd': emd_score(pred, true),
		'js': js_divergence(pred, true),
		'sd_pc': float(np.corrcoef(pred_sd, ratings.std(axis=1))[0, 1]),
	}


@icontract.require(
	lambda predictions, ratings, rater_idx: 'probs' not in predictions or predictions['probs'].shape == (ratings.shape[0], rater_idx.shape[0], 5)
)
@icontract.require(lambda ratings, sources: sources.shape == (ratings.shape[0],))
@icontract.require(lambda predictions, ratings: ratings.ndim == 2 and predictions['pred_mean'].shape == (ratings.shape[0],))
def compute_metrics(
	predictions: Mapping[str, NDArrayF64],
	ratings: MatrixI64,
	sources: VectorI64,
	rater_idx: VectorI64,
) -> dict[str, float]:
	"""汇总全部指标：均分指标以 23 位评分者均分为真值；逐评分者与分布指标只针对参与训练的评分者。"""
	metrics = score_metrics(predictions['pred_mean'], ratings.mean(axis=1), sources)
	if 'probs' in predictions:
		metrics.update(rater_metrics(predictions['probs'], ratings[:, rater_idx]))
		metrics.update(distribution_metrics(predictions['probs'], ratings[:, rater_idx]))
	return metrics


def get_metric_watch_lists(objective: str, eval_every_epoch: bool) -> tuple[list[str], list[str]]:
	"""生成控制台与 CSV 日志监控的指标键名列表。"""
	console_watch = ['train/loss', 'optim/lr']
	if eval_every_epoch:
		console_watch += ['test/pc', 'test/pc_within', 'test/mae']
		if objective != 'mean_mse':
			console_watch += ['test/avg_qwk', 'test/emd']
	csv_watch = list(console_watch)
	if eval_every_epoch:
		csv_watch += ['test/icc', 'test/icc_within', 'test/rmse'] + [f'test/pc_{s}' for s in SOURCES]
	return console_watch, csv_watch


@dataclass
class RatingsRun:
	"""已完成评分交叉验证运行的分析视图；数据、折划分与产物在首次访问时加载，折模型按需加载。"""

	run_dir: Path
	config: RatingsConfig
	device: torch.device

	@property
	def rater_idx(self) -> VectorI64:
		"""参与训练的评分者下标（0-based）。"""
		return rater_indices(self.config.protocol.raters)

	@cached_property
	def data(self) -> RatingsData:
		return load_ratings(self.config.dataset)

	@cached_property
	def fold_configs(self) -> list[FitRatingsConfig]:
		"""fold{k}/ 中各折训练子任务的配置快照，按折序排列。"""
		fold_dirs = sorted(self.run_dir.glob('fold*'), key=lambda d: int(d.name.removeprefix('fold')))
		return [load_task_config(d, FitRatingsConfig) for d in fold_dirs]

	@cached_property
	def folds(self) -> list[tuple[VectorI64, VectorI64]]:
		"""各折的 (train_idx, test_idx)，由训练子任务快照中的图像编号按当前评分表行序映射。"""
		return [(image_rows(self.data.image_ids, c.train_ids), image_rows(self.data.image_ids, c.test_ids)) for c in self.fold_configs]

	@cached_property
	def predictions(self) -> dict[str, np.ndarray]:
		"""predictions.npz：按评分表行序汇总的 OOF 预测及 image_ids、sources、fold、ratings、rater_idx。"""
		with np.load(self.run_dir / 'predictions.npz') as arrays:
			return {key: arrays[key] for key in arrays.files}

	@cached_property
	def metrics(self) -> dict[str, dict[str, float]]:
		"""metrics.json：oof、fold_mean 与 fold_std。"""
		return json.loads((self.run_dir / 'metrics.json').read_text(encoding='utf-8'))

	@icontract.require(lambda self, fold: 0 <= fold < len(self.folds))
	def model(self, fold: int) -> RatingsModel:
		"""按该折训练子任务的配置构建、由 fold{k}/model.pth 严格加载的 eager 评估模型（每次调用重新加载）。"""
		config = self.fold_configs[fold]
		rater_names = [RATER_NAMES[i] for i in rater_indices(config.raters)]
		return load_ratings_model(config.model, rater_names, self.run_dir / f'fold{fold}' / 'model.pth', self.device)

	@icontract.require(lambda self, fold: 0 <= fold < len(self.folds))
	def loader(self, fold: int, split: Literal['train', 'test', 'all']) -> GenericDataLoader:
		"""按历史折顺序装配使用验证变换的推理数据；all 为全部图像，与折无关。"""
		train_idx, test_idx = self.folds[fold]
		indices = {'train': train_idx, 'test': test_idx, 'all': np.arange(len(self.data.image_ids))}[split]
		return make_eval_loader(self.config.training, self.data, indices, self.device)

	def predict(self, fold: int, split: Literal['train', 'test', 'all'] = 'test') -> dict[str, NDArrayF64]:
		"""用该折模型推理，结果格式同 collect_predictions。"""
		model = self.model(fold)
		return collect_predictions(model, Trainer(model, device=self.device, use_amp=self.config.training.use_amp), self.loader(fold, split))


__all__ = [
	'RatingsRun',
	'SCALE',
	'collect_predictions',
	'compute_metrics',
	'distribution_metrics',
	'get_metric_watch_lists',
	'rater_metrics',
	'score_metrics',
]
