"""从 FFHQ 原图生成预训练下脸裁剪，排除分类测试集图像。"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pandas as pd
from PIL import Image
import tyro


@dataclass(frozen=True, slots=True)
class Args:
	source: Path
	split: Path = Path('data/classification/split.csv')
	output: Path = Path('data/pretraining/images')


def crop(source: Path, *, output: Path) -> None:
	with Image.open(source) as image:
		w, h = image.size
		box = (round(0.3 * w), round(0.6 * h), round(0.7 * w), round(0.9 * h))
		image.crop(box).save(output / source.name)


def main(args: Args) -> None:
	split = pd.read_csv(args.split, dtype=str)
	test = split.groupby(split.columns[1]).get_group('test')
	held_out = {Path(name).stem for name in test.iloc[:, 0]}
	files = [p for p in sorted(args.source.iterdir()) if p.suffix == '.png' and p.stem not in held_out]
	args.output.mkdir(parents=True)
	with ProcessPoolExecutor() as pool:
		for _ in pool.map(partial(crop, output=args.output), files, chunksize=32):
			pass
	print(f'Saved {len(files)} pretraining crops to {args.output}')


if __name__ == '__main__':
	main(tyro.cli(Args))
