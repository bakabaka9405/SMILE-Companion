"""评分单次训练子任务：在配置给定的训练与测试图像上训练一个模型，按固定 epoch 训练后评估最后一个 epoch。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch

from daisy.task import RunContext
from daisy.training import CosineAnnealingLR, CSVLog, Eval, RichEpochPrint, Trainer
from daisy.typing import NDArrayF64
from daisy.util import resolve_lr, save_json, set_global_seed
from .config import RATER_NAMES, FitRatingsConfig
from .evaluation import collect_predictions, compute_metrics, get_metric_watch_lists
from .feeders import image_rows, load_ratings, make_fold_loaders, rater_indices
from .method import RatingsMethod, initialize_ratings_model


@dataclass(slots=True, frozen=True)
class FittedRatings:
	"""训练结果：测试图像上的预测（顺序同 test_ids）与指标"""

	predictions: dict[str, NDArrayF64]
	metrics: dict[str, float]


class FitRatings:
	"""评分单次训练子任务；输出目录中写入指标、评分组件参数与可选的模型权重 model.pth"""

	def __init__(self, config: FitRatingsConfig) -> None:
		self.config = config

	def run(self, ctx: RunContext) -> FittedRatings:
		config = self.config
		training_cfg = config.training
		model_cfg = config.model
		output_path = ctx.output_dir
		set_global_seed(training_cfg.seed)
		lr = resolve_lr(training_cfg.batch_size, training_cfg.accum_iter, blr=training_cfg.blr)
		print(f'Effective batch size: {training_cfg.batch_size * training_cfg.accum_iter}, Resolved LR: {lr:.2e}')

		data = load_ratings(config.dataset)
		train_idx = image_rows(data.image_ids, config.train_ids)
		test_idx = image_rows(data.image_ids, config.test_ids)
		rater_idx = rater_indices(config.raters)
		rater_names = [RATER_NAMES[i] for i in rater_idx]
		labels = cast(list[dict[str, int]], data.dataset.labels)

		# 第一阶段：构建数据、训练目标、模型与 Method
		train_loader, test_loader = make_fold_loaders(training_cfg, data, train_idx, test_idx, ctx.device)
		model = initialize_ratings_model(
			model_cfg,
			rater_names,
			ctx.device,
			rater_embedding_weight=training_cfg.rater_embedding_weight,
		)
		model.ratings.init_from_labels([labels[i] for i in train_idx])
		if training_cfg.compile_backend is not None:
			model.compile(backend=training_cfg.compile_backend)

		method = RatingsMethod(
			model,
			lr=lr,
			weight_decay=training_cfg.weight_decay,
			layer_decay=training_cfg.layer_decay,
			clm_threshold_lr_scale=training_cfg.clm_threshold_lr_scale,
			embedding_lr_scale=training_cfg.embedding_lr_scale,
		)
		trainer = Trainer(
			device=ctx.device,
			use_amp=training_cfg.use_amp,
			accum_iter=training_cfg.accum_iter,
			clip_grad=training_cfg.clip_grad,
		)
		trainer.use(method)
		trainer.use(CosineAnnealingLR(lr, min_lr=training_cfg.min_lr, warmup_epochs=training_cfg.warmup_epochs, per_iteration=True))

		def evaluate(tr: Trainer) -> dict[str, float]:
			predictions = collect_predictions(model, tr, test_loader)
			return compute_metrics(predictions, data.ratings[test_idx], data.sources[test_idx], rater_idx)

		# pilot 用：逐 epoch 记录测试指标，用于确定固定训练 epoch 数
		console_watch, csv_watch = get_metric_watch_lists(model_cfg.objective, config.eval_every_epoch)
		if config.eval_every_epoch:
			trainer.use(Eval(evaluate, namespace='test'))
		trainer.use(RichEpochPrint(console_watch))
		if config.log:
			trainer.use(CSVLog(output_path / 'log.csv', watch=csv_watch))

		# 第二阶段：固定 epoch 训练并评估最后一个 epoch
		trainer.fit(train_loader, epochs=training_cfg.epochs)
		predictions = collect_predictions(model, trainer, test_loader)
		metrics = compute_metrics(predictions, data.ratings[test_idx], data.sources[test_idx], rater_idx)
		save_json(output_path / 'metrics.json', metrics)
		for name, content in model.ratings.artifacts().items():
			save_json(output_path / f'{name}.json', content)
		if config.save_model:
			torch.save(model.state_dict(), output_path / 'model.pth')
		return FittedRatings(predictions, metrics)


__all__ = [
	'FitRatings',
	'FittedRatings',
]
