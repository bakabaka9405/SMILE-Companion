"""Smile 评分 k 折交叉验证任务编排。

每折独立训练并评估最后一个 epoch，全部折的测试预测汇总为折外预测，保存为 predictions.npz 并计算指标。
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import icontract
import numpy as np
import torch

from daisy.task import RunContext, register_task
from daisy.typing import NDArrayF64, VectorI64
from daisy.util import save_json, set_global_seed
from .config import FitRatingsConfig, RatingsConfig
from .evaluation import RatingsRun, compute_metrics
from .feeders import load_ratings, make_folds, rater_indices
from .training import FitRatings


@register_task('ratings')
class RatingsCrossValidation:
	"""评分交叉验证任务"""

	config_type: ClassVar = RatingsConfig

	@icontract.require(lambda config: len(set(config.protocol.raters)) == len(config.protocol.raters))
	def __init__(self, config: RatingsConfig) -> None:
		self.config = config

	def run(self, ctx: RunContext) -> None:
		"""编排执行评分交叉验证任务。"""
		config = self.config
		training_cfg = config.training
		protocol = config.protocol
		output_path = ctx.output_dir
		set_global_seed(training_cfg.seed)

		# 第一阶段：数据加载、折划分与参与训练的评分者
		print('\nLoading dataset...')
		data = load_ratings(config.dataset)
		folds = make_folds(protocol, data.sources, data.ratings)
		rater_idx = rater_indices(protocol.raters)

		fold_of = np.full(len(data.image_ids), -1)
		for k, (_, te) in enumerate(folds):
			fold_of[te] = k

		# 第二阶段：逐折训练，子任务的种子为 seed * 100 + k
		fold_predictions: list[dict[str, NDArrayF64]] = []
		fold_indices: list[VectorI64] = []
		fold_metrics: list[dict[str, float]] = []
		for k, (train_idx, test_idx) in enumerate(folds):
			print(f'\n===== Fold {k + 1}/{len(folds)}: train {len(train_idx)}, test {len(test_idx)} =====')
			fold_config = FitRatingsConfig(
				dataset=config.dataset,
				model=config.model,
				training=training_cfg.model_copy(update={'seed': training_cfg.seed * 100 + k}),
				train_ids=data.image_ids[train_idx].tolist(),
				test_ids=data.image_ids[test_idx].tolist(),
				raters=protocol.raters,
				eval_every_epoch=protocol.eval_every_epoch,
				log=config.output.log,
				save_model=config.output.save_models,
			)
			fitted = ctx.run(f'fold{k}', FitRatings(fold_config))
			print(f'Fold {k + 1}: ' + ', '.join(f'{m}={fitted.metrics[m]:.4f}' for m in ('pc', 'pc_within', 'mae') if m in fitted.metrics))

			fold_predictions.append(fitted.predictions)
			fold_indices.append(test_idx)
			fold_metrics.append(fitted.metrics)
			torch.cuda.empty_cache()

		# 第三阶段：汇总 OOF 预测并计算整体指标
		order = np.concatenate(fold_indices).argsort()
		oof = {key: np.concatenate([p[key] for p in fold_predictions])[order] for key in fold_predictions[0]}
		arrays: dict[str, np.ndarray] = {
			'image_ids': data.image_ids,
			'sources': data.sources,
			'fold': fold_of,
			'ratings': data.ratings,
			'rater_idx': rater_idx,
			**oof,
		}
		np.savez(output_path / 'predictions.npz', **arrays)  # ty: ignore[invalid-argument-type]
		oof_metrics = compute_metrics(oof, data.ratings, data.sources, rater_idx)
		summary = {
			'oof': oof_metrics,
			'fold_mean': {m: float(np.mean([f[m] for f in fold_metrics])) for m in fold_metrics[0]},
			'fold_std': {m: float(np.std([f[m] for f in fold_metrics])) for m in fold_metrics[0]},
		}
		save_json(output_path / 'metrics.json', summary)

		print('\nOut-of-fold metrics:')
		for m in ('pc', 'pc_within', 'icc', 'icc_within', 'mae', 'avg_qwk', 'emd'):
			if m in oof_metrics:
				print(f'  {m}: {oof_metrics[m]:.4f}')

	@classmethod
	def open_run(cls, run_dir: Path, config: RatingsConfig, device: torch.device) -> RatingsRun:
		return RatingsRun(run_dir, config, device)


__all__ = [
	'RatingsCrossValidation',
]
