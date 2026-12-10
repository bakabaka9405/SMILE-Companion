"""多任务分类模型与优化器构建组件。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import icontract
import timm
from timm.models.vision_transformer import VisionTransformer
import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer

from daisy.model.mae import create_vit_model, load_mae_pretrained_weights, param_groups_lrd
from daisy.model.multihead import MultiHeadModel
from .config import MultiTaskModelConfig
from .branch import TaskBranchModel


def _build_backbone(model_cfg: MultiTaskModelConfig, *, initialize: bool) -> tuple[nn.Module, int]:
	"""按原始模型来源构建结构；initialize 为 True 时加载训练初始化权重。"""
	if model_cfg.checkpoint_path is not None:
		backbone = create_vit_model(
			model_cfg.name,
			num_classes=0,
			drop_path_rate=model_cfg.drop_path_rate,
			global_pool=model_cfg.global_pool,
			img_size=model_cfg.img_size,
		)

		if initialize:
			load_mae_pretrained_weights(
				backbone,
				checkpoint_path=model_cfg.checkpoint_path,
				init_head=False,
				verbose=False,
				source_grid_size=model_cfg.source_grid_size,
			)
	else:
		model_kwargs: dict[str, Any] = {
			'num_classes': 0,
			'img_size': model_cfg.img_size,
		}
		if model_cfg.drop_path_rate > 0:
			model_kwargs['drop_path_rate'] = model_cfg.drop_path_rate
		if initialize and model_cfg.pretrained and model_cfg.global_pool == 'avg':
			# 严格加载源编码器；平均池化采用新初始化的末端归一化。
			source = timm.create_model(model_cfg.name, pretrained=True, global_pool='token', **model_kwargs)
			backbone = timm.create_model(model_cfg.name, pretrained=False, global_pool='avg', **model_kwargs)
			weights = source.state_dict()
			del weights['norm.weight'], weights['norm.bias']
			weights.update({key: value for key, value in backbone.state_dict().items() if key.startswith('fc_norm.')})
			backbone.load_state_dict(weights, strict=True)
		else:
			backbone = timm.create_model(model_cfg.name, pretrained=model_cfg.pretrained and initialize, global_pool=model_cfg.global_pool, **model_kwargs)

	feature_dim = cast(int, backbone.num_features)
	return backbone, feature_dim


@icontract.ensure(lambda num_classes, result: result.num_classes == dict(num_classes))
def _create_multihead_model(model_cfg: MultiTaskModelConfig, num_classes: Mapping[str, int], *, initialize: bool) -> MultiHeadModel:
	"""创建共享 backbone 的多任务模型。

	任务分支使用 TaskBranchModel，平行线性头使用 MultiHeadModel。
	"""
	backbone, feature_dim = _build_backbone(model_cfg, initialize=initialize)
	if model_cfg.structure == 'task_branch':
		groups = [[task] for task in num_classes]
		return TaskBranchModel(
			cast(VisionTransformer, backbone), num_classes, groups=groups, depth=model_cfg.branch_depth, tokens=model_cfg.branch_tokens
		)
	return MultiHeadModel(backbone, num_classes, feature_dim=feature_dim)


def create_multihead_model(model_cfg: MultiTaskModelConfig, num_classes: Mapping[str, int]) -> MultiHeadModel:
	"""仅构建结构，用于完整模型权重恢复。"""
	return _create_multihead_model(model_cfg, num_classes, initialize=False)


@icontract.require(lambda model_cfg: model_cfg.checkpoint_path is None or model_cfg.checkpoint_path.is_file())
def create_training_model(model_cfg: MultiTaskModelConfig, num_classes: Mapping[str, int]) -> MultiHeadModel:
	"""加载预训练编码器、配置适配策略并创建任务头。"""
	return _create_multihead_model(model_cfg, num_classes, initialize=True)


@icontract.require(lambda layer_decay: 0 < layer_decay <= 1)
@icontract.require(lambda weight_decay: weight_decay >= 0)
@icontract.require(lambda lr: lr > 0)
def build_lrd_optimizer(
	model: MultiHeadModel,
	lr: float,
	weight_decay: float,
	*,
	layer_decay: float,
	is_cuda: bool,
) -> Optimizer:
	"""构建带 layer-wise lr decay 的 AdamW 优化器。

	在 model.backbone 上应用 param_groups_lrd；backbone 以外的参数以 lr_scale=1.0 分为 decay/no-decay 组。
	"""
	param_groups = param_groups_lrd(
		model.backbone,
		weight_decay=weight_decay,
		no_weight_decay_list=list(cast(VisionTransformer, model.backbone).no_weight_decay()),
		layer_decay=layer_decay,
	)

	head_decay_params: list[torch.nn.Parameter] = []
	head_no_decay_params: list[torch.nn.Parameter] = []
	depth = len(cast(nn.Sequential, cast(VisionTransformer, model.backbone).blocks))

	for name, p in model.named_parameters():
		if name.startswith('backbone.') or not p.requires_grad:
			continue
		block = model.branch_block(name) if isinstance(model, TaskBranchModel) else None
		if block is not None:
			# 复制 block 沿用 backbone 第 block 个 block 的 layer decay 系数
			param_groups.append(
				{
					'params': [p],
					'weight_decay': 0.0 if p.ndim == 1 else weight_decay,
					'lr_scale': layer_decay ** (depth - block),
				}
			)
		elif p.ndim > 1:
			head_decay_params.append(p)
		else:
			head_no_decay_params.append(p)

	if head_decay_params:
		param_groups.append(
			{
				'params': head_decay_params,
				'weight_decay': weight_decay,
				'lr_scale': 1.0,
			}
		)
	if head_no_decay_params:
		param_groups.append(
			{
				'params': head_no_decay_params,
				'weight_decay': 0.0,
				'lr_scale': 1.0,
			}
		)

	return AdamW(
		param_groups,
		lr=lr,
		betas=(0.9, 0.999),
		fused=is_cuda,
	)
