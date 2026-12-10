"""评分策略：独立评分者、分解评分者与连续均分。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any, cast

import icontract
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils._pytree import tree_map

from daisy.model.ordinal import HEADS, OrdinalHead


class RatingsHead(nn.Module, ABC):
	@icontract.require(lambda rater_names: len(rater_names) > 0)
	def __init__(self, rater_names: Sequence[str]) -> None:
		super().__init__()
		self.rater_names = tuple(rater_names)

	@abstractmethod
	def forward(self, features: Tensor) -> dict[str, Any]:
		"""features 为池化特征 (B, D)。"""

	@abstractmethod
	def loss(self, outputs: dict[str, Any], targets: dict[str, Tensor]) -> Tensor: ...

	@abstractmethod
	def predict(self, outputs: dict[str, Any]) -> dict[str, Tensor]: ...

	@abstractmethod
	def evaluation_outputs(self, outputs: dict[str, Any]) -> dict[str, Tensor]: ...

	def high_lr_parameters(self) -> tuple[nn.Parameter, ...]:
		return ()

	def embedding_parameters(self) -> tuple[nn.Parameter, ...]:
		"""学习率按 embedding_lr_scale 缩放的评分者审美偏好；默认无。"""
		return ()

	def init_from_labels(self, labels: Sequence[dict[str, int]]) -> None:
		"""按训练图像的评分频率初始化；默认无需初始化。"""

	def artifacts(self) -> dict[str, Any]:
		"""训练后需要保存的参数，文件名（不含扩展名）到可 JSON 序列化的内容；默认无。"""
		return {}


class IndependentRatingsHead(RatingsHead):
	"""对各评分者的损失取平均，以概率最高的类别解码。"""

	def __init__(self, rater_names: Sequence[str], heads: Sequence[OrdinalHead[Any]]) -> None:
		super().__init__(rater_names)
		self.heads = nn.ModuleDict(dict(zip(self.rater_names, heads, strict=True)))

	def forward(self, features: Tensor) -> dict[str, Any]:
		return {r: head(features) for r, head in self.heads.items()}

	def loss(self, outputs: dict[str, Any], targets: dict[str, Tensor]) -> Tensor:
		return torch.stack([cast(OrdinalHead[Any], head).loss(outputs[r], targets[r].long()) for r, head in self.heads.items()]).mean()

	def probabilities(self, outputs: dict[str, Any]) -> Tensor:
		return torch.stack(
			[cast(Any, head).probabilities(tree_map(lambda value: value.float(), outputs[r])) for r, head in self.heads.items()], dim=1
		)

	def predict(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		pred = self.probabilities(outputs).argmax(dim=-1) + 1
		return {r: pred[:, j] for j, r in enumerate(self.rater_names)}

	def evaluation_outputs(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		return {'probs': self.probabilities(outputs)}

	def high_lr_parameters(self) -> tuple[nn.Parameter, ...]:
		return tuple(p for head in self.heads.values() for p in cast(OrdinalHead[Any], head).high_lr_parameters())

	def init_from_labels(self, labels: Sequence[dict[str, int]]) -> None:
		for r, head in self.heads.items():
			cast(OrdinalHead[Any], head).init_from_counts(_counts(labels, r))

	def artifacts(self) -> dict[str, Any]:
		"""各评分者预测头的参数按名称汇总为 {名称: {评分者: 内容}}。"""
		per_rater = {r: cast(OrdinalHead[Any], head).artifacts() for r, head in self.heads.items()}
		return {name: {r: values[name] for r, values in per_rater.items()} for name in per_rater[self.rater_names[0]]}


@icontract.require(lambda score, delta: delta.shape == (score.shape[1], 3))
@icontract.require(lambda score, threshold: threshold.shape == (score.shape[1],))
@icontract.require(lambda score: score.ndim == 2)
def clm_log_probabilities_batched(score: Tensor, threshold: Tensor, delta: Tensor) -> Tensor:
	"""批量计算各评分者的累积链接类别对数概率。"""
	score = score.float()
	gaps = F.softplus(delta.float())
	tau = threshold.float().unsqueeze(-1) + torch.cat([gaps.new_zeros(gaps.shape[0], 1), gaps.cumsum(dim=-1)], dim=-1)
	first = F.logsigmoid(tau[:, 0] - score)
	last = F.logsigmoid(score - tau[:, -1])
	mid = F.logsigmoid(tau[:, 1:] - score.unsqueeze(-1)) + F.logsigmoid(score.unsqueeze(-1) - tau[:, :-1]) + F.logsigmoid(delta.float())
	return torch.cat([first.unsqueeze(-1), mid, last.unsqueeze(-1)], dim=-1)


class FactorRatingsHead(RatingsHead):
	"""群体审美、评分者尺度与评分者特异偏好的分解 CLM；审美维度坐标经无仿射的 BatchNorm 标准化，
	坐标尺度固定后，个人偏好 e_j 的收缩对应真实的偏好强度。"""

	@icontract.require(lambda rater_embedding_weight: rater_embedding_weight >= 0)
	@icontract.require(lambda rank: rank >= 0)
	def __init__(
		self,
		feature_dim: int,
		rater_names: Sequence[str],
		rank: int,
		*,
		rater_embedding_weight: float = 0.01,
	) -> None:
		super().__init__(rater_names)
		self.rater_embedding_weight = rater_embedding_weight
		self.rank = rank
		self.consensus = nn.Linear(feature_dim, 1, bias=False)
		# 保留既有折模型中的线性投影参数键 factor.proj.weight。
		self.factor = nn.Sequential(OrderedDict(proj=nn.Linear(feature_dim, rank, bias=False)))
		self.factor_norm = nn.BatchNorm1d(rank, affine=False) if rank > 0 else nn.Identity()
		self.rater_embedding = nn.Parameter(torch.zeros(len(rater_names), rank))
		self.rater_log_weight = nn.Parameter(torch.zeros(len(rater_names)))
		self.threshold = nn.Parameter(torch.zeros(len(rater_names)))
		self.delta = nn.Parameter(torch.zeros(len(rater_names), 3))

	def forward(self, features: Tensor) -> dict[str, Any]:
		factors = self.factor_norm(self.factor(features)) if self.rank > 0 else features.new_zeros(features.shape[0], 0)
		consensus = self.consensus(features).squeeze(-1)
		score = consensus.unsqueeze(-1) * self.rater_log_weight.exp() + factors @ self.rater_embedding.T
		log_probs = clm_log_probabilities_batched(score, self.threshold, self.delta)
		return {r: log_probs[:, j] for j, r in enumerate(self.rater_names)}

	def loss(self, outputs: dict[str, Any], targets: dict[str, Tensor]) -> Tensor:
		loss = torch.stack([F.nll_loss(outputs[r], targets[r].long()) for r in self.rater_names]).mean()
		return loss + self.rater_embedding_weight * self.rater_embedding.pow(2).sum(dim=1).mean()

	def probabilities(self, outputs: dict[str, Any]) -> Tensor:
		return torch.stack([outputs[r].float().exp() for r in self.rater_names], dim=1)

	def predict(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		pred = self.probabilities(outputs).argmax(dim=-1) + 1
		return {r: pred[:, j] for j, r in enumerate(self.rater_names)}

	def evaluation_outputs(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		return {'probs': self.probabilities(outputs)}

	def high_lr_parameters(self) -> tuple[nn.Parameter, ...]:
		return self.threshold, self.delta, self.rater_embedding, self.rater_log_weight

	def embedding_parameters(self) -> tuple[nn.Parameter, ...]:
		return (self.rater_embedding,)

	@torch.no_grad()
	def init_from_labels(self, labels: Sequence[dict[str, int]]) -> None:
		for j, r in enumerate(self.rater_names):
			counts = _counts(labels, r)
			tau = torch.logit(counts.cumsum(0)[:-1] / counts.sum())
			self.threshold[j] = tau[0]
			self.delta[j] = torch.log(torch.expm1(tau.diff()))

	def ordered_thresholds(self) -> Tensor:
		gaps = F.softplus(self.delta.float())
		return self.threshold.float().unsqueeze(-1) + torch.cat([gaps.new_zeros(gaps.shape[0], 1), gaps.cumsum(dim=-1)], dim=-1)

	def artifacts(self) -> dict[str, Any]:
		"""各评分者的有序阈值 thresholds，以及逐评分者参数 rater_parameters（阈值、群体跟随程度、审美偏好）。"""
		tau = self.ordered_thresholds().detach().cpu().tolist()
		weight = self.rater_log_weight.detach().exp().cpu().tolist()
		embedding = self.rater_embedding.detach().cpu().tolist()
		return {
			'thresholds': dict(zip(self.rater_names, tau, strict=True)),
			'rater_parameters': {
				r: {'thresholds': tau[j], 'consensus_weight': weight[j], 'embedding': embedding[j]} for j, r in enumerate(self.rater_names)
			},
		}


class MeanRatingsHead(RatingsHead):
	"""直接预测 1–5 连续均分。"""

	def __init__(self, feature_dim: int, rater_names: Sequence[str]) -> None:
		super().__init__(rater_names)
		self.fc = nn.Linear(feature_dim, 1)

	def forward(self, features: Tensor) -> dict[str, Any]:
		return {'mean_score': self.fc(features).squeeze(-1)}

	def loss(self, outputs: dict[str, Any], targets: dict[str, Tensor]) -> Tensor:
		target = torch.stack([targets[r].float() for r in self.rater_names], dim=1).mean(dim=1) + 1.0
		return F.mse_loss(outputs['mean_score'], target)

	def predict(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		return {'mean_score': outputs['mean_score']}

	def evaluation_outputs(self, outputs: dict[str, Any]) -> dict[str, Tensor]:
		return {'pred_mean': outputs['mean_score'].float()}


@icontract.require(lambda labels: len(labels) > 0)
@icontract.require(lambda labels, rater: all(0 <= label[rater] < 5 for label in labels))
def _counts(labels: Sequence[dict[str, int]], rater: str) -> Tensor:
	return torch.bincount(torch.tensor([label[rater] for label in labels]), minlength=5).double() + 1.0


def build_ratings_head(
	feature_dim: int,
	rater_names: Sequence[str],
	objective: str,
	*,
	rank: int = 4,
	rater_embedding_weight: float = 0.01,
) -> RatingsHead:
	"""在装配边界选择评分策略。"""
	if objective == 'clm_factor':
		return FactorRatingsHead(feature_dim, rater_names, rank, rater_embedding_weight=rater_embedding_weight)
	if objective == 'mean_mse':
		return MeanRatingsHead(feature_dim, rater_names)
	return IndependentRatingsHead(rater_names, [HEADS[objective](feature_dim, 5) for _ in rater_names])
