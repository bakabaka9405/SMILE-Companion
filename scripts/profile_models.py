"""比较融合分类模型与七个独立分类模型的计算量、显存和推理时间。"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import platform
import time
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
import tyro

from daisy.task import import_files, open_run

ROOT = Path(__file__).resolve().parents[1]
import_files([ROOT / 'src/smile_companion/classification/task.py'])

from smile_companion.classification.evaluation import MultiTaskClassificationRun  # noqa: E402


@dataclass(frozen=True, slots=True)
class Args:
	exp: Path = Path('outputs/experiments')
	out: Path = Path('outputs/results/cost')
	warmup: int = 20
	iterations: int = 100


@dataclass(frozen=True, slots=True)
class Measurement:
	model: str
	batch_size: int
	parameters: int
	additional_parameters: int
	parameter_mib: float
	gflops_per_image: float
	resident_mib: float
	peak_allocated_mib: float
	activation_peak_mib: float
	batch_ms_mean: float
	batch_ms_median: float
	batch_ms_p95: float
	wall_ms_per_batch: float
	images_per_second: float


@torch.no_grad()
def measure(name: str, models: list[nn.Module], batch_size: int, args: Args) -> Measurement:
	"""所有独立模型同时驻留 GPU，按顺序完成同一批图像的全部属性。"""
	images = torch.randn(batch_size, 3, 112, 224, device='cuda')
	parameters = sum(p.numel() for model in models for p in model.parameters())
	backbone_parameters = sum(p.numel() for model in models for p in cast(nn.Module, model.backbone).parameters())
	parameter_bytes = sum(p.numel() * p.element_size() for model in models for p in model.parameters())

	def forward() -> None:
		# 与正式推理相同，使用 CUDA 默认 float16 autocast；输入已位于设备上。
		with torch.autocast('cuda'):
			for model in models:
				model(images)

	with FlopCounterMode(display=False) as counter:
		forward()
	gflops = counter.get_total_flops() / batch_size / 1e9
	for _ in range(args.warmup):
		forward()
	torch.cuda.synchronize()
	resident = torch.cuda.memory_allocated()
	torch.cuda.reset_peak_memory_stats()
	starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
	ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.iterations)]
	t0 = time.perf_counter()
	for start, end in zip(starts, ends, strict=True):
		start.record()
		forward()
		end.record()
	torch.cuda.synchronize()
	wall_ms = (time.perf_counter() - t0) * 1000 / args.iterations
	peak = torch.cuda.max_memory_allocated()
	times = np.array([start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)])
	return Measurement(
		name,
		batch_size,
		parameters,
		parameters - backbone_parameters,
		parameter_bytes / 2**20,
		gflops,
		resident / 2**20,
		peak / 2**20,
		(peak - resident) / 2**20,
		float(times.mean()),
		float(np.median(times)),
		float(np.percentile(times, 95)),
		wall_ms,
		batch_size * 1000 / wall_ms,
	)


def main(args: Args) -> None:
	device = torch.device('cuda')

	def classifier(relative: str) -> nn.Module:
		return open_run(args.exp / relative, MultiTaskClassificationRun, device=device).model

	builders: dict[str, Callable[[], list[nn.Module]]] = {
		'七个属性各自独立训练完整模型': lambda: [classifier(f'single_task/task{k}_train1.0_seed42') for k in range(1, 8)],
		'共享前十一个块与七个八词元分支': lambda: [classifier('branch/tokens8_depth1_train1.0_seed42')],
	}
	args.out.mkdir(parents=True, exist_ok=True)
	metadata = {
		'gpu': torch.cuda.get_device_name(),
		'torch': torch.__version__,
		'cuda': torch.version.cuda,
		'python': platform.python_version(),
		'input_shape': [3, 112, 224],
		'mode': 'eager eval, no_grad, float16 autocast',
		'warmup': args.warmup,
		'iterations': args.iterations,
		'flop_counter': 'torch.utils.flop_counter.FlopCounterMode',
		'flops_convention': 'multiply-add = 2 FLOPs; registered operations, predominantly convolution and matrix multiplication',
		'timing_scope': 'resident GPU input; all attribute models run sequentially; excludes image decoding and transfer',
		'memory_scope': 'PyTorch allocated bytes in this process; all independent models resident simultaneously; excludes CUDA context',
	}
	(args.out / 'protocol.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
	rows = []
	for name, builder in builders.items():
		models = builder()
		for batch_size in (1, 32):
			row = asdict(measure(name, models, batch_size, args))
			rows.append(row)
			print(row, flush=True)
		del models
		gc.collect()
		torch.cuda.empty_cache()
		pd.DataFrame(rows).to_csv(args.out / 'model_costs.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
	main(tyro.cli(Args))
