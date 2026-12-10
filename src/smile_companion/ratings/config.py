"""Smile 评分任务配置与常量定义。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field
import tyro.conf

from daisy.task.base import BaseConfig, BaseOutputConfig, BaseTaskConfig

RatingsObjective = Literal['mean_mse', 'ce', 'clm', 'clm_factor']

RATER_NAMES: tuple[str, ...] = tuple(f'rater_{i:02d}' for i in range(1, 24))
SOURCES: tuple[str, ...] = ('CelebA', 'SCUT-FBP5500', 'FFHQ')


class RatingsDatasetConfig(BaseConfig):
	"""评分数据集配置"""

	root: Path
	ratings: Path
	sheet: str


class RatingsProtocolConfig(BaseConfig):
	"""评估协议配置

	按“来源 × 来源内均分分箱”分层的 k 折交叉验证；每张图像恰好在一个折中作为测试样本，汇总为 out-of-fold 预测。
	"""

	n_folds: int = 5
	fold_seed: int = 0
	score_bins: int = 5
	raters: tuple[int, ...] = ()  # 参与训练的评分者编号（1-based），为空时使用全部 23 位
	eval_every_epoch: bool = False
	# 读取既有交叉验证快照时接受原先记录的默认值。
	adapt_sizes: tuple[()] = ()
	adapt_draws: Literal[3] = 3


class RatingsModelConfig(BaseConfig):
	"""评分模型配置：支持加载本地预训练检查点或官方预训练权重"""

	name: str = 'vit_base_patch16'
	pretrained: bool = False
	checkpoint_path: Path | None = None
	source_grid_size: tuple[int, int] | None = (7, 14)
	img_size: tuple[int, int] = (112, 224)
	global_pool: str = 'avg'
	drop_path_rate: float = 0.1
	objective: RatingsObjective = 'clm'
	rank: int = 4  # clm_factor：评分者特异性偏差的审美维度数，0 表示只有群体审美与评分者整体偏差
	# 既有快照记录了学习评分者尺度和线性投影的设置。
	learn_rater_scale: Literal[True] = True
	factor_readout: Literal['linear'] = 'linear'


class RatingsTransformConfig(BaseConfig):
	"""输入归一化配置"""

	mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
	std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class RatingsTrainingConfig(BaseConfig):
	"""评分训练配置"""

	seed: int = 0
	epochs: int = 50
	batch_size: int = 64
	blr: float = 0.001
	accum_iter: int = 1
	weight_decay: float = 0.05
	layer_decay: float = 0.75
	warmup_epochs: int = 5
	min_lr: float = 1e-6
	num_workers: int | tuple[int, int] = (8, 1)
	use_amp: bool = True
	clip_grad: float | None = None
	clm_threshold_lr_scale: float = 100.0
	embedding_lr_scale: float = 100.0  # clm_factor：评分者审美偏好 e_j 的学习率倍率
	rater_embedding_weight: float = 0.01  # clm_factor：评分者审美偏好的 L2 收缩系数
	compile_backend: str | None = None
	transform: RatingsTransformConfig = Field(default_factory=RatingsTransformConfig)


class RatingsOutputConfig(BaseOutputConfig):
	"""评分输出配置"""

	save_models: bool = False


class RatingsConfig(BaseTaskConfig):
	"""微笑评分任务根配置"""

	task_type: Annotated[str, tyro.conf.Suppress] = 'ratings'
	dataset: RatingsDatasetConfig
	protocol: RatingsProtocolConfig = Field(default_factory=RatingsProtocolConfig)
	model: RatingsModelConfig
	training: RatingsTrainingConfig = Field(default_factory=RatingsTrainingConfig)
	output: RatingsOutputConfig = Field(default_factory=RatingsOutputConfig)


class FitRatingsConfig(BaseConfig):
	"""单折训练配置：训练与测试图像以图像编号给出。"""

	dataset: RatingsDatasetConfig
	model: RatingsModelConfig
	training: RatingsTrainingConfig
	train_ids: list[int]
	test_ids: list[int]
	raters: tuple[int, ...] = ()  # 参与训练的评分者编号（1-based），为空时使用全部 23 位
	eval_every_epoch: bool = False
	log: bool = True
	save_model: bool = False


__all__ = [
	'RATER_NAMES',
	'SOURCES',
	'FitRatingsConfig',
	'RatingsConfig',
	'RatingsDatasetConfig',
	'RatingsModelConfig',
	'RatingsOutputConfig',
	'RatingsProtocolConfig',
	'RatingsTrainingConfig',
	'RatingsTransformConfig',
]
