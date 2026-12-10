"""微笑形态属性的标注与训练划分。"""

from __future__ import annotations

from pathlib import Path

import icontract
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from daisy.dataset.disk_dataset import DiskDataset
from daisy.feeder import (
	ColumnLabelSpec,
	FeederSplits,
	parse_column_split_indices,
	parse_multitask_table,
	read_sheet,
	register_feeder,
)

class TargetColumnParams(BaseModel):
	"""单个标注任务的列参数"""

	model_config = ConfigDict(extra='forbid')

	column: int | str
	num_classes: int = Field(ge=2)
	offset: int = 0


class SmileSheetParams(BaseModel):
	"""FFHQ 微笑多任务标注表参数"""

	model_config = ConfigDict(extra='forbid')

	root: Path
	sheet: Path
	targets: dict[str, TargetColumnParams] = Field(min_length=1)
	split_table: Path
	split_column: int | str = 1
	train: int | str = 'training'
	val: int | str = 'validation'
	test: int | str = 'test'


@register_feeder('smile_multitask_sheet')
@icontract.require(lambda params: len({params.train, params.val, params.test}) == 3, 'train / val / test 的划分取值须互不相同')
@icontract.require(lambda params: params.split_table.is_file())
@icontract.require(lambda params: params.sheet.is_file())
@icontract.require(lambda params: params.root.is_dir())
def smile_multitask_sheet(params: SmileSheetParams, *, seed: int | None) -> FeederSplits:
	"""读取多任务标注表，并按划分表的划分列生成 train / val / test"""
	# 读取标注表中的图像路径与各任务标签
	df = read_sheet(params.sheet, have_header=True)
	specs = {
		name: ColumnLabelSpec(column=t.column, num_classes=t.num_classes, offset=t.offset, class_dict=None)
		for name, t in params.targets.items()
	}
	files, labels = parse_multitask_table(df, params.root, specs)
	dataset = DiskDataset(files, labels, nn.Identity())

	# 按划分表逐样本分配划分，划分表须完整覆盖标注表
	split_df = read_sheet(params.split_table, have_header=True)
	partitions = {'train': params.train, 'val': params.val, 'test': params.test}
	index_groups = parse_column_split_indices(
		dataset.file_paths,
		split_df,
		root=params.root,
		image_column=0,
		assignment_column=params.split_column,
		partition_values=list(partitions.values()),
	)
	return {name: dataset.subset(indices) for name, indices in zip(partitions, index_groups)}
