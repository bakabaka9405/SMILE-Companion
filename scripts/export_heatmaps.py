"""导出分类的内生词元注意力热图，以及评分模型折外均分的 Grad-CAM。"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget
from pytorch_grad_cam.utils.reshape_transforms import vit_reshape_transform
from timm.models.vision_transformer import VisionTransformer
import torch
from torch import Tensor, nn
import torch.nn.functional as F
import tyro

from daisy.task import import_files, open_run

ROOT = Path(__file__).resolve().parents[1]
import_files([ROOT / 'src/smile_companion/classification/task.py', ROOT / 'src/smile_companion/ratings/task.py'])

from smile_companion.classification.branch import TaskBranchModel  # noqa: E402
from smile_companion.classification.evaluation import MultiTaskClassificationRun  # noqa: E402
from smile_companion.classification.feeders import SmileSheetParams  # noqa: E402
from smile_companion.ratings.config import SOURCES  # noqa: E402
from smile_companion.ratings.evaluation import RatingsRun  # noqa: E402
from smile_companion.ratings.method import RatingsModel  # noqa: E402

ATTRIBUTE_NAMES = (
	'Smile line',
	'Smile arc',
	'Posterior tooth display',
	'Lower incisor display',
	'Lower lip–incisal edge',
	'Upper lip curvature',
	'Buccal corridor',
)
# 原版式以 100 DPI 显示，像素与字号按输出 DPI 等比缩放。
DPI = 240
SCALE = DPI / 100
FONT = ImageFont.load_default(size=round(12 * SCALE))


@dataclass(frozen=True, slots=True)
class Args:
	section: Literal['classification', 'ratings']
	exp: Path = Path('outputs/experiments')
	out: Path = Path('outputs/results')


def pixels(images: Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> np.ndarray:
	"""恢复与模型输入区域严格对齐的显示图像。"""
	images = images.detach().cpu()
	return (images * torch.tensor(std).view(1, 3, 1, 1) + torch.tensor(mean).view(1, 3, 1, 1)).clamp(0, 1).permute(0, 2, 3, 1).numpy()


def save_panels(path: Path, titles: list[str], images: list[np.ndarray], columns: int) -> None:
	"""按目标 DPI 保存 JPEG 面板，并直接在输出尺寸绘制标题。"""
	height, width = (round(size * SCALE) for size in images[0].shape[:2])
	header = round(38 * SCALE)
	rows = (len(images) + columns - 1) // columns
	canvas = Image.new('RGB', (columns * width, rows * (height + header)), 'white')
	draw = ImageDraw.Draw(canvas)
	for index, (title, image) in enumerate(zip(titles, images, strict=True)):
		x, y = index % columns * width, index // columns * (height + header)
		draw.multiline_text((x + 3 * SCALE, y + 2 * SCALE), title, font=FONT, fill='black', spacing=round(SCALE))
		panel = Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)
		canvas.paste(panel, (x, y + header))
	# 质量 90 用于轻度压缩；4:4:4 保留文字和热图的色彩边界。
	canvas.save(path, dpi=(DPI, DPI), quality=90, subsampling=0)


@torch.no_grad()
def classification(args: Args) -> None:
	"""八张融合注意力取均值；每个属性按自身热图最大值独立归一化。"""
	run = open_run(args.exp / 'branch/tokens8_depth1_train1.0_seed42', MultiTaskClassificationRun, device=torch.device('cuda'))
	model = cast(TaskBranchModel, run.model)
	params = cast(SmileSheetParams, run.config.dataset.params)
	transform = run.config.training.transform
	grid = cast(VisionTransformer, model.backbone).patch_embed.grid_size
	predictions = run.test_predictions
	assert predictions.files == list(run.datasets['test'].file_paths)
	output = args.out / 'heatmaps/classification/FFHQ'
	output.mkdir(parents=True, exist_ok=True)

	maps, manifest, offset = [], [], 0
	for images, _ in run.loader(batch_size=16, num_workers=0):
		weights = model.token_maps(images).cpu().reshape(len(images), len(model.groups), 8, *grid)
		assert torch.isfinite(weights).all()
		np.testing.assert_allclose(weights.sum(dim=(-1, -2)).numpy(), 1.0, atol=1e-5)
		maps.append(weights.numpy())
		mean_maps = weights.mean(dim=2)
		upsampled = F.interpolate(mean_maps, size=images.shape[-2:], mode='bilinear', align_corners=False).numpy()
		backgrounds = pixels(images, transform.mean, transform.std)
		for index, image in enumerate(backgrounds):
			row = offset + index
			scale_maxima = {}
			panels = [(image * 255).round().astype(np.uint8)]
			titles = [predictions.files[row].name]
			for g, (task, name) in enumerate(zip(run.num_classes, ATTRIBUTE_NAMES, strict=True)):
				mask = upsampled[index, g]
				maximum = float(mask.max())
				scale_maxima[f'scale_max_{task}'] = maximum
				value = predictions.tasks[task]
				class_offset = params.targets[task].offset
				titles.append(f'{name}\nTrue: {int(value.targets[row]) - class_offset}; Predicted: {int(value.predictions[row]) - class_offset}')
				panels.append(show_cam_on_image(image, mask / maximum, use_rgb=True))
			filename = f'{predictions.files[row].stem}.jpg'
			save_panels(output / filename, titles, panels, 4)
			manifest.append({'file': str(predictions.files[row]), 'heatmap': filename, **scale_maxima})
		offset += len(images)

	np.savez_compressed(output / 'token_attention.npz', maps=np.concatenate(maps), files=np.array([str(p) for p in predictions.files]))
	pd.DataFrame(manifest).to_csv(output / 'manifest.csv', index=False, encoding='utf-8-sig')
	print(f'Rendered {len(manifest)} classification heatmaps for FFHQ', flush=True)


class MeanScoreModel(nn.Module):
	"""将评分模型的字典输出转换成 Grad-CAM 所需的逐图像标量。"""

	def __init__(self, model: RatingsModel) -> None:
		super().__init__()
		self.model = model
		self.forward = self.mean_score

	def mean_score(self, images: Tensor) -> Tensor:
		probs = self.model.ratings.evaluation_outputs(self.model(images))['probs']
		return (probs @ torch.arange(1, 6, device=probs.device, dtype=probs.dtype)).mean(dim=1)


def ratings(args: Args) -> None:
	"""每张图像仅使用未训练该图像的折模型；归因为提高预测群体均分的区域。"""
	run = open_run(args.out / 'ratings_training', RatingsRun, device=torch.device('cuda'))
	run.config.training.num_workers = 0
	run.config.training.batch_size = 16
	output = args.out / 'heatmaps/ratings'
	output.mkdir(parents=True, exist_ok=True)
	transform = run.config.training.transform
	maps = np.empty((len(run.data.image_ids), 112, 224), dtype=np.float32)
	rows = []
	for fold, (_, indices) in enumerate(run.folds):
		model = run.model(fold)
		wrapped = MeanScoreModel(model)
		cam = GradCAM(
			model=wrapped,
			target_layers=[cast(nn.Sequential, cast(VisionTransformer, model.backbone).blocks)[-1].norm1],
			reshape_transform=partial(vit_reshape_transform, height=7, width=14),
		)
		offset = 0
		for images, _ in run.loader(fold, 'test'):
			weights = cam(images, targets=[RawScoresOutputTarget() for _ in images])  # ty: ignore[invalid-argument-type]
			predicted = cam.outputs.detach().cpu().numpy()
			assert np.isfinite(weights).all()
			backgrounds = pixels(images, transform.mean, transform.std)
			for index, image in enumerate(backgrounds):
				row = indices[offset + index]
				image_id = int(run.data.image_ids[row])
				truth = float(run.data.ratings[row].mean())
				maps[row] = weights[index]
				overlay = show_cam_on_image(image, weights[index], use_rgb=True)
				filename = f'{image_id:04d}.jpg'
				save_panels(
					output / filename,
					[
						f'{run.data.dataset.file_paths[row].name}\nTrue: {truth:.3f}',
						f'Predicted: {predicted[index]:.3f}',
					],
					[(image * 255).round().astype(np.uint8), overlay],
					2,
				)
				rows.append(
					{
						'image_id': image_id,
						'source': SOURCES[run.data.sources[row]],
						'fold': fold,
						'file': str(run.data.dataset.file_paths[row]),
						'heatmap': filename,
						'true_mean': truth,
						'pred_mean_float32': float(predicted[index]),
						'pred_mean_autocast': float(run.predictions['pred_mean'][row]),
					}
				)
			offset += len(images)
		# 显式释放库注册的 hook；异常由调用方直接接收。
		cam.activations_and_grads.release()
		del cam, wrapped, model
		torch.cuda.empty_cache()
		print(f'Rendered {offset} out-of-fold ratings heatmaps for fold {fold + 1}', flush=True)
	assert len(rows) == len(run.data.image_ids) == 1000
	np.savez_compressed(output / 'gradcam.npz', maps=maps, image_ids=run.data.image_ids)
	pd.DataFrame(rows).sort_values('image_id').to_csv(output / 'manifest.csv', index=False, encoding='utf-8-sig')


def main(args: Args) -> None:
	{'classification': classification, 'ratings': ratings}[args.section](args)


if __name__ == '__main__':
	main(tyro.cli(Args))
