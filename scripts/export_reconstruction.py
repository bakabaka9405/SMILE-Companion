"""在相同的掩码下比较四档预训练数据规模的重建误差。"""

from pathlib import Path

from visualize_mae_reconstruction import Args, main

PRETRAIN = Path('outputs/experiments/unlabeled_scale/pretrain')
CHECKPOINTS = {
	'10%': PRETRAIN / 'unlabeled_scale_010/checkpoint_1000.pth',
	'25%': PRETRAIN / 'unlabeled_scale_025/checkpoint_0400.pth',
	'50%': PRETRAIN / 'unlabeled_scale_050/checkpoint_0200.pth',
	'100%': Path('outputs/experiments/pretrain/imagenet_mae_ffhq/checkpoint_0100.pth'),
}


if __name__ == '__main__':
	main(Args(checkpoints=CHECKPOINTS, output_dir=Path('outputs/results/reconstruction/mask0.75'), mask_ratio=0.75, batch_size=16))
