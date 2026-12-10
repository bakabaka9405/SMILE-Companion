"""多任务分类任务配置"""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator
import tyro.conf

from daisy.multitask_classification import ClassificationMetric
from daisy.task.base import BaseConfig, BaseOutputConfig, BaseTaskConfig
from daisy.task.shared import DatasetConfig


class MultiTaskModelConfig(BaseConfig):
	"""多任务模型配置"""

	# 任务名到类别数的映射，决定多任务头结构并用于校验 feeder 产出的标签
	num_classes: dict[str, int] = Field(min_length=1)
	name: str = 'vit_base_patch16_224'
	pretrained: bool = False
	img_size: int | tuple[int, int] = (112, 224)
	drop_path_rate: float = 0.0
	checkpoint_path: Path | None = None
	source_grid_size: tuple[int, int] | None = None
	global_pool: str = 'token'
	# 七属性头结构：parallel 为平行线性头；task_branch 为任务分支
	structure: Literal['parallel', 'task_branch'] = 'parallel'
	branch_depth: int = Field(default=2, ge=1)  # task_branch：按任务组复制的末尾 block 数
	branch_tokens: int = Field(default=0, ge=0)  # task_branch：> 0 时各组把共享 patch token 融合为该数量的组专属 token 后进入分支
	task_groups: None = None  # 既有快照以 None 记录每个属性独立使用一个分支


class MultiTaskTransformConfig(BaseConfig):
	"""数据增强配置"""

	mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
	std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class MultiTaskTrainingConfig(BaseConfig):
	"""多任务训练配置"""

	seed: int | None = None
	epochs: int = 50
	batch_size: int = 64
	blr: float | None = None  # 基础学习率，按 lr = blr * batch_size * accum_iter / 256 换算
	lr: float | None = None  # 实际学习率，与 blr 二选一
	weight_decay: float = 0.05
	layer_decay: float | None = None
	warmup_epochs: int = 5
	min_lr: float = 1e-6
	per_iteration: bool = False
	smoothing: float = 0.1
	task_weighting: Literal['equal'] = 'equal'  # 既有快照记录的损失设置
	accum_iter: int = 1
	use_scheduler: bool = True
	use_amp: bool = True
	clip_grad: bool = False
	max_norm: float = 1.0
	num_workers: int | tuple[int, int] = 6
	compile_backend: str | None = None
	transform: MultiTaskTransformConfig = Field(default_factory=MultiTaskTransformConfig)

	@model_validator(mode='after')
	def _check_learning_rate(self) -> Self:
		"""blr 与 lr 互斥，二者至多设置一个。"""
		if self.blr is not None and self.lr is not None:
			raise ValueError('training.blr and training.lr are mutually exclusive')
		return self


class MultiTaskEvaluationConfig(BaseConfig):
	"""多任务评估配置"""

	val_metrics: list[ClassificationMetric] = ['f1', 'acc']
	test_metrics: list[ClassificationMetric] = ['acc', 'precision', 'recall', 'f1', 'auroc']
	average_metrics: list[ClassificationMetric] = ['f1']
	watch_metric: str = 'avg_f1'
	watch_mode: Literal['min', 'max'] = 'max'

	@field_validator('val_metrics', 'test_metrics')
	@classmethod
	def _validate_nonempty_metrics(cls, v: list[ClassificationMetric]) -> list[ClassificationMetric]:
		if not v:
			raise ValueError('Metrics list must not be empty')
		if len(v) != len(set(v)):
			raise ValueError(f'Duplicate metrics found: {v}')
		return v

	@field_validator('average_metrics')
	@classmethod
	def _validate_average_metrics(cls, v: list[ClassificationMetric]) -> list[ClassificationMetric]:
		if len(v) != len(set(v)):
			raise ValueError(f'Duplicate metrics found: {v}')
		return v

	@model_validator(mode='after')
	def _validate_averages_subset(self) -> Self:
		val_set = set(self.val_metrics)
		avg_set = set(self.average_metrics)
		if not avg_set.issubset(val_set):
			raise ValueError(f'average_metrics ({self.average_metrics}) must be a subset of val_metrics ({self.val_metrics})')
		return self


class MultiTaskClassificationConfig(BaseTaskConfig):
	"""多任务分类任务配置"""

	task_type: Annotated[str, tyro.conf.Suppress] = 'multitask_classification'
	train_ratio: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
	# 仅训练并评估指定任务，None 表示 model.num_classes 中的全部任务
	targets: list[str] | None = None
	output: BaseOutputConfig = Field(default_factory=BaseOutputConfig)
	dataset: DatasetConfig
	model: MultiTaskModelConfig
	training: MultiTaskTrainingConfig = Field(default_factory=MultiTaskTrainingConfig)
	evaluation: MultiTaskEvaluationConfig = Field(default_factory=MultiTaskEvaluationConfig)

	@model_validator(mode='after')
	def _validate_targets(self) -> Self:
		if self.targets is not None and (not self.targets or not set(self.targets) <= self.model.num_classes.keys()):
			raise ValueError(f'targets {self.targets} must be a non-empty subset of model.num_classes {list(self.model.num_classes)}')
		return self

	@model_validator(mode='after')
	def _validate_watched_metric(self) -> Self:
		if not self.output.save_best:
			return self
		valid_watch = val_metric_names(self.targets or list(self.model.num_classes), self.evaluation)
		if self.evaluation.watch_metric not in valid_watch:
			raise ValueError(
				f"watch_metric '{self.evaluation.watch_metric}' is not available in validation metrics. Available metrics: {sorted(valid_watch)}"
			)
		return self


def val_metric_names(tasks: Sequence[str], evaluation: MultiTaskEvaluationConfig) -> list[str]:
	"""训练期验证指标的键名（不含 val/ 前缀）：先按任务列出 {task}_{metric}，再列出任务平均 avg_{metric}。"""
	return [f'{t}_{m}' for t in tasks for m in evaluation.val_metrics] + [f'avg_{m}' for m in evaluation.average_metrics]
