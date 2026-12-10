"""共享特征模型、评分训练 Method 与模型装配。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override

import icontract
import timm
from timm.models.vision_transformer import VisionTransformer
import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer

from daisy.method.base import Method
from daisy.model.mae import create_vit_model, load_mae_pretrained_weights, param_groups_lrd
from .config import RatingsModelConfig
from .heads import RatingsHead, build_ratings_head


class RatingsModel(nn.Module):
	"""共享特征提取与已构造的评分组件。"""

	def __init__(self, backbone: nn.Module, ratings: RatingsHead) -> None:
		super().__init__()
		self.backbone = backbone
		self.ratings = ratings

	@property
	def rater_names(self) -> tuple[str, ...]:
		return self.ratings.rater_names

	@override
	@icontract.require(lambda images: images.ndim == 4)
	def forward(self, images: Tensor) -> dict[str, Any]:
		backbone = cast(VisionTransformer, self.backbone)
		features = backbone.forward_head(backbone.forward_features(images), pre_logits=True)
		return self.ratings(features)


class RatingsMethod(Method[RatingsModel]):
	"""评分损失委托评分组件，管理优化器。"""

	@override
	@icontract.require(lambda embedding_lr_scale: embedding_lr_scale > 0)
	@icontract.require(lambda clm_threshold_lr_scale: clm_threshold_lr_scale > 0)
	@icontract.require(lambda layer_decay: 0 < layer_decay <= 1)
	@icontract.require(lambda weight_decay: weight_decay >= 0)
	@icontract.require(lambda lr: lr > 0)
	def __init__(
		self,
		model: RatingsModel,
		*,
		lr: float,
		weight_decay: float = 0.05,
		layer_decay: float = 0.75,
		clm_threshold_lr_scale: float = 100.0,
		embedding_lr_scale: float = 100.0,
	) -> None:
		self.layer_decay = layer_decay
		self.clm_threshold_lr_scale = clm_threshold_lr_scale
		self.embedding_lr_scale = embedding_lr_scale
		super().__init__(model, lr=lr, weight_decay=weight_decay)

	@override
	def build_optimizer(self, model: RatingsModel, *, lr: float, weight_decay: float) -> Optimizer:
		"""保留 backbone 的 Layer-wise LR Decay 与评分组件特殊参数倍率。"""
		param_groups = param_groups_lrd(
			model.backbone,
			weight_decay=weight_decay,
			no_weight_decay_list=list(cast(Any, model.backbone).no_weight_decay()),
			layer_decay=self.layer_decay,
		)
		high_lr = {id(p) for p in model.ratings.high_lr_parameters()}
		embedding_ids = {id(p) for p in model.ratings.embedding_parameters()}
		decay: list[nn.Parameter] = []
		no_decay: list[nn.Parameter] = []
		threshold: list[nn.Parameter] = []
		embedding: list[nn.Parameter] = []
		for name, p in model.named_parameters():
			if name.startswith('backbone.') or not p.requires_grad:
				continue
			if id(p) in embedding_ids:
				embedding.append(p)
			elif id(p) in high_lr:
				threshold.append(p)
			elif p.ndim <= 1:
				no_decay.append(p)
			else:
				decay.append(p)
		groups = (
			(decay, weight_decay, 1.0),
			(no_decay, 0.0, 1.0),
			(threshold, 0.0, self.clm_threshold_lr_scale),
			(embedding, 0.0, self.embedding_lr_scale),
		)
		for params, wd, scale in groups:
			if params:
				param_groups.append({'params': params, 'weight_decay': wd, 'lr_scale': scale})
		kwargs: dict[str, Any] = {'lr': lr, 'weight_decay': weight_decay}
		if next(model.parameters()).device.type == 'cuda':
			kwargs['fused'] = True
		return AdamW(param_groups, **kwargs)

	@icontract.require(lambda self, batch: set(self.model.rater_names) <= batch[1].keys())
	@icontract.require(lambda batch: batch[0].ndim == 4)
	@icontract.ensure(lambda result: result.ndim == 0)
	def process(self, batch: tuple[Tensor, dict[str, Tensor]]) -> Tensor:
		images, targets = batch
		return self.model.ratings.loss(self.model(images), targets)

	@override
	def inference_step(self, X: Tensor) -> dict[str, Any]:
		return self.model(X)

	@override
	def predict_step(self, X: Tensor) -> dict[str, Tensor]:
		return self.model.ratings.predict(self.inference_step(X))


@icontract.require(lambda model_cfg, initialize: not initialize or model_cfg.checkpoint_path is None or model_cfg.checkpoint_path.is_file())
def _build_backbone(model_cfg: RatingsModelConfig, *, initialize: bool) -> nn.Module:
	"""按模型来源构建主干网络；initialize 为 True 时加载预训练初始化权重。"""
	if model_cfg.checkpoint_path is not None:
		backbone = create_vit_model(
			model_cfg.name, num_classes=0, img_size=model_cfg.img_size, global_pool=model_cfg.global_pool, drop_path_rate=model_cfg.drop_path_rate
		)
		if initialize:
			load_mae_pretrained_weights(
				backbone, checkpoint_path=model_cfg.checkpoint_path, init_head=False, verbose=False, source_grid_size=model_cfg.source_grid_size
			)
		return backbone

	if initialize and model_cfg.pretrained and model_cfg.global_pool == 'avg':
		# 严格加载源编码器；平均池化采用新初始化的末端归一化。
		source = timm.create_model(
			model_cfg.name,
			pretrained=True,
			num_classes=0,
			img_size=model_cfg.img_size,
			global_pool='token',
			drop_path_rate=model_cfg.drop_path_rate,
		)
		backbone = timm.create_model(
			model_cfg.name,
			pretrained=False,
			num_classes=0,
			img_size=model_cfg.img_size,
			global_pool=model_cfg.global_pool,
			drop_path_rate=model_cfg.drop_path_rate,
		)
		weights = source.state_dict()
		del weights['norm.weight'], weights['norm.bias']
		weights.update({key: value for key, value in backbone.state_dict().items() if key.startswith('fc_norm.')})
		backbone.load_state_dict(weights, strict=True)
		return backbone
	return timm.create_model(
		model_cfg.name,
		pretrained=model_cfg.pretrained and initialize,
		num_classes=0,
		img_size=model_cfg.img_size,
		global_pool=model_cfg.global_pool,
		drop_path_rate=model_cfg.drop_path_rate,
	)


def build_ratings_model(model_cfg: RatingsModelConfig, rater_names: Sequence[str], device: torch.device) -> RatingsModel:
	"""只构建完整模型结构，供完整检查点恢复使用。"""
	return _assemble_ratings_model(model_cfg, rater_names, _build_backbone(model_cfg, initialize=False)).to(device)


@icontract.require(lambda checkpoint: checkpoint.is_file())
def load_ratings_model(model_cfg: RatingsModelConfig, rater_names: Sequence[str], checkpoint: Path, device: torch.device) -> RatingsModel:
	"""构建完整模型结构并严格加载 checkpoint，返回 eval 模式的 eager 模型。"""
	model = build_ratings_model(model_cfg, rater_names, device)
	model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
	return model.eval()


def initialize_ratings_model(
	model_cfg: RatingsModelConfig,
	rater_names: Sequence[str],
	device: torch.device,
	*,
	rater_embedding_weight: float = 0.01,
) -> RatingsModel:
	"""装配评分策略，backbone 加载预训练权重。"""
	return _assemble_ratings_model(
		model_cfg,
		rater_names,
		_build_backbone(model_cfg, initialize=True),
		rater_embedding_weight=rater_embedding_weight,
	).to(device)


def _assemble_ratings_model(
	model_cfg: RatingsModelConfig,
	rater_names: Sequence[str],
	backbone: nn.Module,
	*,
	rater_embedding_weight: float = 0.01,
) -> RatingsModel:
	feature_dim = cast(int, backbone.num_features)
	ratings = build_ratings_head(
		feature_dim,
		rater_names,
		model_cfg.objective,
		rank=model_cfg.rank,
		rater_embedding_weight=rater_embedding_weight,
	)
	return RatingsModel(backbone, ratings)


__all__ = [
	'RatingsMethod',
	'RatingsModel',
	'build_ratings_model',
	'initialize_ratings_model',
	'load_ratings_model',
]
