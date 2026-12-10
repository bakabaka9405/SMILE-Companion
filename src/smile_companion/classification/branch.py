"""任务分支：共享前若干个 block，末尾 depth 个 block 按任务组复制，每组独立读出。

tokens > 0 时，各组先由 TokenLearner 式的空间注意力把共享主干输出的 patch token 融合为 tokens 个组专属 token，分支只处理这些 token。
"""

import copy
from collections.abc import Mapping, Sequence
from typing import cast, override

import icontract
import torch
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor, nn

from daisy.model.multihead import MultiHeadModel


class TokenLearner(nn.Module):
	"""k 张空间注意力图（逐 token 线性打分，在空间维 softmax），每张图对 patch token 加权求和得到一个融合 token。"""

	@icontract.require(lambda dim, tokens: dim > 0 and tokens > 0)
	def __init__(self, dim: int, tokens: int) -> None:
		super().__init__()
		self.norm = nn.LayerNorm(dim, eps=1e-6)
		self.score = nn.Linear(dim, tokens)
		nn.init.normal_(self.score.weight, std=0.02)
		nn.init.zeros_(self.score.bias)

	@override
	@icontract.require(lambda x: x.ndim == 3)
	@icontract.ensure(lambda self, x, result: result.shape == (x.shape[0], self.score.out_features, x.shape[2]))
	def forward(self, x: Tensor) -> Tensor:
		return self.maps(x) @ x

	@icontract.require(lambda x: x.ndim == 3)
	@icontract.ensure(lambda self, x, result: result.shape == (x.shape[0], self.score.out_features, x.shape[1]))
	def maps(self, x: Tensor) -> Tensor:
		"""(B, k, N)：每个融合 token 在 patch token 上的权重。"""
		return self.score(self.norm(x)).transpose(1, 2).softmax(dim=-1)


class TaskBranchModel(MultiHeadModel):
	"""第 0 组沿用 backbone 原有的末尾 block 与末端归一化，其余组使用其复制（同一预训练初始化）。

	末端归一化：avg pool 的 backbone 为池化后的 fc_norm；token pool 的 backbone（如 IN21k 有监督权重）为逐 token 的 norm，
	此时分支输出先逐 token 归一化再取平均（cls token 不进入分支，需 tokens > 0）。
	复制 block 的参数名为 branches.{组号 − 1}.{i}，i 为该 block 在 backbone 中的序号（切片复制保留原序号），优化器按该层的 layer decay 分组。
	"""

	@icontract.require(lambda num_classes, groups: sorted(t for g in groups for t in g) == sorted(num_classes), '任务组须恰好划分全部任务')
	@icontract.require(lambda groups: len(groups) > 0 and all(len(g) > 0 for g in groups))
	@icontract.require(lambda tokens: tokens >= 0)
	@icontract.require(lambda backbone, depth: 1 <= depth <= len(backbone.blocks))
	@icontract.require(
		lambda backbone, tokens: backbone.global_pool == 'avg' or (backbone.global_pool == 'token' and tokens > 0),
		'token pool 的 backbone 须使用融合 token',
	)
	@icontract.require(lambda backbone: backbone.num_classes == 0)
	def __init__(
		self, backbone: VisionTransformer, num_classes: Mapping[str, int], *, groups: Sequence[Sequence[str]], depth: int, tokens: int = 0
	) -> None:
		super().__init__(backbone, num_classes, feature_dim=backbone.num_features)
		blocks = cast(nn.Sequential, backbone.blocks)
		self.split: int = len(blocks) - depth
		self.token_pool: bool = backbone.global_pool == 'token'
		self.groups: tuple[tuple[str, ...], ...] = tuple(tuple(g) for g in groups)
		self.branches = nn.ModuleList([copy.deepcopy(blocks[self.split :]) for _ in self.groups[1:]])
		self.norms = nn.ModuleList([copy.deepcopy(self.final_norm()) for _ in self.groups[1:]])
		self.learners = nn.ModuleList([TokenLearner(backbone.num_features, tokens) for _ in self.groups] if tokens > 0 else [])

	def final_norm(self) -> nn.Module:
		"""backbone 原有的末端归一化（第 0 组使用）。"""
		vit = cast(VisionTransformer, self.backbone)
		return vit.norm if self.token_pool else vit.fc_norm

	@icontract.ensure(lambda self, result: result is None or self.split <= result < len(cast(nn.Sequential, self.backbone.blocks)))
	def branch_block(self, name: str) -> int | None:
		"""复制 block 参数对应的 backbone block 序号（0 起）；其他参数返回 None。"""
		parts = name.split('.')
		return int(parts[2]) if parts[0] == 'branches' else None

	@icontract.require(lambda images: images.ndim == 4)
	def trunk(self, images: Tensor) -> Tensor:
		"""(B, 1 + N, D)：共享 block 的输出。"""
		vit = cast(VisionTransformer, self.backbone)
		x = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(images))))
		return cast(nn.Sequential, vit.blocks)[: self.split](x)

	@override
	@icontract.require(lambda images: images.ndim == 4)
	@icontract.ensure(lambda self, result: result.keys() == self.num_classes.keys())
	def forward(self, images: Tensor) -> dict[str, Tensor]:
		vit = cast(VisionTransformer, self.backbone)
		x = self.trunk(images)
		paths = [(cast(nn.Sequential, vit.blocks)[self.split :], self.final_norm()), *zip(self.branches, self.norms, strict=True)]
		features: dict[str, Tensor] = {}
		for g, (tasks, (branch, norm)) in enumerate(zip(self.groups, paths, strict=True)):
			if self.learners:
				y = branch(self.learners[g](x[:, vit.num_prefix_tokens :]))
			else:
				y = branch(x)[:, vit.num_prefix_tokens :]
			pooled = vit.head_drop(norm(y).mean(dim=1) if self.token_pool else norm(vit.norm(y).mean(dim=1)))
			features.update(dict.fromkeys(tasks, pooled))
		return {task: head(features[task]) for task, head in zip(self.num_classes, self.heads, strict=True)}

	@torch.no_grad()
	@icontract.require(lambda self: len(self.learners) > 0)
	def token_maps(self, images: Tensor) -> Tensor:
		"""(B, G, k, N)：各组融合 token 的空间权重（供可视化）。"""
		patches = self.trunk(images)[:, cast(VisionTransformer, self.backbone).num_prefix_tokens :]
		return torch.stack([cast(TokenLearner, learner).maps(patches) for learner in self.learners], dim=1)
