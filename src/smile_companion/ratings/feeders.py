"""Smile 评分数据加载、折划分与 DataLoader 装配。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import icontract
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn

from .config import (
	RATER_NAMES,
	SOURCES,
	RatingsDatasetConfig,
	RatingsProtocolConfig,
	RatingsTrainingConfig,
)
from daisy.dataset.disk_dataset import DiskDataset
from daisy.feeder import read_sheet
from daisy.typing import GenericDataLoader, MatrixI64, VectorI64
from daisy.util import to_2tuple
from daisy.util.data import make_dataloader
from daisy.util.transform import get_rectangle_train_transform, get_rectangle_val_transform

@dataclass(slots=True, frozen=True)
class RatingsData:
	"""评分数据集加载结果，全部数组按评分表行序对齐"""

	dataset: DiskDataset
	image_ids: VectorI64  # (N,) 图像编号
	sources: VectorI64  # (N,) 数据集下标
	ratings: MatrixI64  # (N, 23) 原始评分 1–5


@icontract.require(lambda dataset_cfg: dataset_cfg.ratings.is_file())
@icontract.require(lambda dataset_cfg: dataset_cfg.root.is_dir())
@icontract.ensure(lambda result: result.sources.shape == result.image_ids.shape and len(result.dataset) == result.image_ids.shape[0])
@icontract.ensure(lambda result: result.ratings.shape == (result.image_ids.shape[0], len(RATER_NAMES)))
def load_ratings(dataset_cfg: RatingsDatasetConfig) -> RatingsData:
	"""加载全部评分样本；标签为 23 位评分者的 0-based 评分。"""
	df = read_sheet(dataset_cfg.ratings, sheet_name=dataset_cfg.sheet, have_header=True)
	image_ids = df['ID'].to_numpy(dtype=np.int64)
	ratings = df.iloc[:, 1:24].to_numpy(dtype=np.int64)
	sources = np.array([SOURCES.index(source) for source in df['source']], dtype=np.int64)

	image_map = {int(p.stem): p for p in Path(dataset_cfg.root).iterdir() if p.suffix in ('.jpg', '.png')}
	labels = [{rater: int(ratings[i, j] - 1) for j, rater in enumerate(RATER_NAMES)} for i in range(len(image_ids))]

	dataset = DiskDataset([image_map[int(i)] for i in image_ids], labels, nn.Identity())
	return RatingsData(dataset=dataset, image_ids=image_ids, sources=sources, ratings=ratings)


@icontract.require(lambda raters: all(1 <= i <= len(RATER_NAMES) for i in raters), '评分者编号须为 1–23')
def rater_indices(raters: tuple[int, ...]) -> VectorI64:
	"""参与训练的评分者下标（0-based）；raters 为空时为全部 23 位。"""
	return np.array([i - 1 for i in raters], dtype=np.int64) if raters else np.arange(len(RATER_NAMES), dtype=np.int64)


@icontract.require(lambda protocol: protocol.score_bins >= 1)
@icontract.require(lambda protocol: protocol.n_folds >= 2)
@icontract.require(lambda sources: sources.min() >= 0 and sources.max() < len(SOURCES))
@icontract.require(lambda sources, ratings: ratings.ndim == 2 and sources.shape == (ratings.shape[0],))
@icontract.ensure(
	lambda sources, result: np.array_equal(np.sort(np.concatenate([te for _, te in result])), np.arange(sources.shape[0])),
	'每个样本恰好在一个折中作为测试样本',
)
@icontract.ensure(lambda result: all(np.intersect1d(tr, te).size == 0 for tr, te in result), '训练集与测试集不相交')
@icontract.ensure(lambda protocol, result: len(result) == protocol.n_folds)
def make_folds(protocol: RatingsProtocolConfig, sources: VectorI64, ratings: MatrixI64) -> list[tuple[VectorI64, VectorI64]]:
	"""生成按“来源 × 来源内均分分位箱”分层的 (train_idx, test_idx) 折列表。"""
	mean = ratings.mean(axis=1)
	bins = np.zeros(len(mean), dtype=int)
	for s in range(len(SOURCES)):
		mask = sources == s
		bins[mask] = mean[mask].argsort().argsort() * protocol.score_bins // mask.sum()
	strata = sources * protocol.score_bins + bins
	skf = StratifiedKFold(protocol.n_folds, shuffle=True, random_state=protocol.fold_seed)
	return list(skf.split(mean, strata))


@icontract.require(lambda image_ids: np.unique(image_ids).shape == image_ids.shape, '图像编号须互不相同')
def image_rows(image_ids: VectorI64, ids: Sequence[int]) -> VectorI64:
	"""图像编号 ids 在评分表中的行号，顺序与 ids 一致。"""
	row_of = {int(image_id): row for row, image_id in enumerate(image_ids)}
	return np.array([row_of[i] for i in ids], dtype=np.int64)


@icontract.require(lambda train_idx, test_idx: np.intersect1d(train_idx, test_idx).size == 0, '训练集与测试集不相交')
def make_fold_loaders(
	training_cfg: RatingsTrainingConfig,
	data: RatingsData,
	train_idx: VectorI64,
	test_idx: VectorI64,
	device: torch.device,
) -> tuple[GenericDataLoader, GenericDataLoader]:
	"""为一组训练与测试图像装配 DataLoader。"""
	transform_cfg = training_cfg.transform
	train_ds = data.dataset.subset(train_idx.tolist())
	test_ds = data.dataset.subset(test_idx.tolist())
	train_ds.setTransform(get_rectangle_train_transform(mean=transform_cfg.mean, std=transform_cfg.std))
	test_ds.setTransform(get_rectangle_val_transform(mean=transform_cfg.mean, std=transform_cfg.std))

	train_workers, test_workers = to_2tuple(training_cfg.num_workers)

	train_loader = make_dataloader(
		train_ds, training_cfg.batch_size, device, shuffle=True, drop_last=True, num_workers=train_workers
	)
	test_loader = make_dataloader(
		test_ds, training_cfg.batch_size, device, shuffle=False, drop_last=False, num_workers=test_workers
	)
	return train_loader, test_loader


def make_eval_loader(training_cfg: RatingsTrainingConfig, data: RatingsData, idx: VectorI64, device: torch.device) -> GenericDataLoader:
	"""按测试变换（无数据增强）为任意图像子集装配 DataLoader。"""
	transform_cfg = training_cfg.transform
	ds = data.dataset.subset(idx.tolist())
	ds.setTransform(get_rectangle_val_transform(mean=transform_cfg.mean, std=transform_cfg.std))
	_, workers = to_2tuple(training_cfg.num_workers)
	return make_dataloader(ds, training_cfg.batch_size, device, shuffle=False, drop_last=False, num_workers=workers)


__all__ = [
	'RatingsData',
	'image_rows',
	'load_ratings',
	'make_eval_loader',
	'make_fold_loaders',
	'make_folds',
	'rater_indices',
]
