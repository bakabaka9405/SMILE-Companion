"""掩码自编码器的确定性评估数据与像素重建。"""

from pathlib import Path

import icontract
import torch

from daisy.model.mae import MaskedAutoencoderViT, create_mae_model
from daisy.task import feed, load_config
from daisy.util import Prefetcher, make_dataloader, to_2tuple
from daisy.util.transform import get_rectangle_val_transform

from ..classification import feeders  # noqa: F401 注册 feeder
from ..classification.config import MultiTaskClassificationConfig

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_reconstruction_data(
	task_path: Path, *, device: torch.device, batch_size: int,
) -> tuple[int | tuple[int, int], Prefetcher]:
	"""沿用分类任务的 test 划分，固定图像尺寸、归一化与样本顺序，供多个检查点共享可视化样本。"""
	config = load_config(task_path)
	assert isinstance(config, MultiTaskClassificationConfig)
	input_size = config.model.img_size
	dataset = feed(config.dataset, seed=config.training.seed)['test']
	dataset.setTransform(get_rectangle_val_transform(input_size=to_2tuple(input_size), mean=MEAN, std=STD))
	return input_size, make_dataloader(
		dataset, batch_size=batch_size, device=device, shuffle=False, drop_last=False, pin_memory=device.type == 'cuda',
	)


def load_mae(
	path: Path, img_size: int | tuple[int, int], device: torch.device,
	*, model_name: str = 'mae_vit_base_patch16',
) -> tuple[MaskedAutoencoderViT, bool]:
	"""加载完整 MAE 检查点；官方权重采用 norm_pix_loss 与当前网格位置编码。"""
	model = create_mae_model(model_name, img_size=img_size)
	checkpoint = torch.load(path, map_location='cpu', weights_only=False)
	norm_pix_loss = bool(checkpoint['config']['training']['norm_pix_loss']) if 'config' in checkpoint else True
	state = checkpoint['model'].copy()
	# 固定 sin-cos 位置编码按目标网格重建，支持官方正方形权重用于矩形图像。
	state['pos_embed'] = model.pos_embed
	state['decoder_pos_embed'] = model.decoder_pos_embed
	model.load_state_dict(state, strict=True)
	return model.to(device).eval(), norm_pix_loss


@torch.no_grad()
@icontract.require(lambda mask_ratio: 0 < mask_ratio < 1)
def reconstruct(
	model: MaskedAutoencoderViT, images: torch.Tensor, *, norm_pix_loss: bool,
	mask_ratio: float, mask_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	"""返回像素重建、像素掩码与逐样本像素 MSE；该 MSE 不等同于训练损失。"""
	torch.manual_seed(mask_seed)
	pred, mask = model(images, mask_ratio)
	target = model.patchify(images)
	if norm_pix_loss:
		mean = target.mean(dim=-1, keepdim=True)
		std = (target.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
		pred = pred * std + mean

	patch_mse = ((pred - target) ** 2).mean(dim=-1)
	sample_mse = (patch_mse * mask).sum(dim=1) / mask.sum(dim=1)
	return model.unpatchify(pred), model.unpatchify(mask.unsqueeze(-1).expand_as(pred)), sample_mse
