"""MAE 重建可视化：在同一批 test 图像、同一掩码下对比多个 MAE 预训练权重的重建结果

输出：
- reconstruction_grid.png：每行一个样本，列依次为原图、掩码输入、各权重的重建（可见 patch 保留原图）
- reconstruction_loss.csv：各权重在全部 test 图像上被遮挡 patch 的像素 MSE（归一化图像尺度，与训练时是否使用 norm_pix_loss 无关）
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import tyro

from daisy.task.imports import import_files
from daisy.typing import ImageU8

PROJ_DIR = Path(__file__).resolve().parents[1]
DATA_TASK = PROJ_DIR / 'tasks' / 'classification' / 'base.toml'
import_files([PROJ_DIR / 'src/smile_companion/pretrain/evaluation.py'])
from smile_companion.pretrain.evaluation import MEAN, STD, load_mae, load_reconstruction_data, reconstruct
HEADER_HEIGHT = 20
PAD = 2


@dataclass(frozen=True, slots=True)
class Args:
	"""MAE 重建可视化参数

	Args:
		checkpoints: 名称到 MAE 检查点（含 decoder）的映射，按给定顺序排列
		output_dir: 输出目录
		num_samples: 网格图中展示的 test 样本数
		mask_ratio: 掩码比例
		mask_seed: 掩码随机种子，各权重共用同一组掩码
		batch_size: 推理批大小
	"""

	checkpoints: dict[str, Path]
	output_dir: Path
	num_samples: int = 16
	mask_ratio: float = 0.75
	mask_seed: int = 0
	batch_size: int = 50


def to_uint8(image: torch.Tensor) -> ImageU8:
	"""(C, H, W) 归一化张量 -> (H, W, C) uint8"""
	mean = torch.tensor(MEAN, device=image.device).view(3, 1, 1)
	std = torch.tensor(STD, device=image.device).view(3, 1, 1)
	pixels = (image * std + mean).clamp(0, 1)
	return (pixels.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def render_grid(columns: list[tuple[str, list[ImageU8]]]) -> Image.Image:
	num_rows = len(columns[0][1])
	tile_h, tile_w = columns[0][1][0].shape[:2]
	width = len(columns) * (tile_w + PAD) + PAD
	height = HEADER_HEIGHT + num_rows * (tile_h + PAD) + PAD
	canvas = Image.new('RGB', (width, height), 'white')
	draw = ImageDraw.Draw(canvas)
	for col, (title, tiles) in enumerate(columns):
		x = PAD + col * (tile_w + PAD)
		draw.text((x + 4, 4), title, fill='black')
		for row, tile in enumerate(tiles):
			canvas.paste(Image.fromarray(tile), (x, HEADER_HEIGHT + PAD + row * (tile_h + PAD)))
	return canvas


def main(args: Args) -> None:
	device = torch.device('cuda')
	img_size, loader = load_reconstruction_data(DATA_TASK, device=device, batch_size=args.batch_size)
	batches: list[torch.Tensor] = [images for images, _ in loader]
	shown = torch.cat(batches)[: args.num_samples]

	originals = [to_uint8(image) for image in shown]
	columns: list[tuple[str, list[ImageU8]]] = [('original', originals)]
	loss_rows: list[dict[str, Any]] = []
	for name, path in args.checkpoints.items():
		print(f'Reconstructing with {name}: {path}')
		model, norm_pix_loss = load_mae(path, img_size, device)
		pixels, pixel_masks, losses = [], [], []
		# 批次划分与种子对各权重一致，保证掩码相同
		for batch_idx, images in enumerate(batches):
			batch_pixels, batch_mask, batch_loss = reconstruct(
				model, images, norm_pix_loss=norm_pix_loss, mask_ratio=args.mask_ratio, mask_seed=args.mask_seed + batch_idx
			)
			pixels.append(batch_pixels)
			pixel_masks.append(batch_mask)
			losses.append(batch_loss)
		recon = torch.cat(pixels)[: args.num_samples]
		mask = torch.cat(pixel_masks)[: args.num_samples]
		loss = torch.cat(losses)

		if len(columns) == 1:
			masked_input = shown * (1 - mask)
			columns.append(('masked', [to_uint8(image) for image in masked_input]))
		pasted = shown * (1 - mask) + recon * mask
		columns.append((name, [to_uint8(image) for image in pasted]))
		loss_rows.append({
			'model': name,
			'checkpoint': str(path),
			'norm_pix_loss': norm_pix_loss,
			'mse_mean': loss.mean().item(),
			'mse_std': loss.std().item(),
			'num_images': len(loss),
		})
		del model
		torch.cuda.empty_cache()

	args.output_dir.mkdir(parents=True, exist_ok=True)
	grid_path = args.output_dir / 'reconstruction_grid.png'
	render_grid(columns).save(grid_path)
	loss_path = args.output_dir / 'reconstruction_loss.csv'
	with open(loss_path, 'w', newline='', encoding='utf-8') as f:
		writer = csv.DictWriter(f, fieldnames=list(loss_rows[0]))
		writer.writeheader()
		writer.writerows(loss_rows)
	for row in loss_rows:
		print(f'  {row["model"]}: masked patch MSE = {row["mse_mean"]:.4f} ± {row["mse_std"]:.4f}')
	print(f'Saved {grid_path} and {loss_path}')


if __name__ == '__main__':
	main(tyro.cli(Args))
