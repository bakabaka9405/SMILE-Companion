"""在全部编码类别上绘制内部测试的 ROC、DCA 和混淆矩阵。"""

from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import tyro

from daisy.metrics.dca import compute_multiclass_dca_curves
from daisy.metrics.plot import plot_roc_curve


@dataclass(frozen=True, slots=True)
class Attribute:
	task: str
	name: str
	first_label: int
	classes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Args:
	"""Args:
	predictions_dir: 预测 CSV 与 sample_counts.csv 所在目录
	out_dir: 输出目录（默认写入独立新目录以保留旧图）
	"""

	predictions_dir: Path = Path('outputs/results/predictions')
	out_dir: Path = Path('outputs/figures/classification_diagnostics')


# 类别顺序采用当前标注编码，尤其保留下唇关系与颊廊的有序重编码。
ATTRIBUTES = (
	Attribute('smile_line', 'Smile line', 1, ('High', 'Medium', 'Low')),
	Attribute('smile_arc', 'Smile arc', 0, ('None', 'Upward', 'Straight', 'Downward')),
	Attribute(
		'posterior_tooth_display',
		'Posterior tooth display',
		0,
		('None', 'Canine visible', 'First premolar visible', 'Second premolar visible', 'First molar visible'),
	),
	Attribute('lower_incisor_display', 'Lower incisor display', 1, ('Not exposed', 'Partially exposed', 'Fully exposed')),
	Attribute('lower_lip_incisal_edge', 'Lower lip–incisal edge', 1, ('No lip contact', 'Slight contact', 'Covered')),
	Attribute('upper_lip_curvature', 'Upper lip curvature', 1, ('Upward', 'Straight', 'Downward')),
	Attribute('buccal_corridor', 'Buccal corridor', 1, ('Absent', 'Unilateral', 'Present')),
)


def plot_dca(ax: Axes, probabilities: np.ndarray, targets: np.ndarray, attribute: Attribute) -> None:
	"""绘制逐类别 DCA 曲线与相应的 Treat-all 参考线。"""
	curves = compute_multiclass_dca_curves(targets, probabilities, mode='ovr')
	thresholds = curves['class_0'].thresholds

	ax.plot(thresholds, np.zeros_like(thresholds), linestyle='--', color='0.55', linewidth=1.0, label='Treat none')

	cmap = plt.get_cmap('tab10')
	y_values = [np.zeros_like(thresholds)]
	for cls_idx, cls_name in enumerate(attribute.classes):
		color = cmap(cls_idx / len(attribute.classes))
		curve = curves[f'class_{cls_idx}']
		y_values.append(curve.net_benefit)
		ax.plot(curve.thresholds, curve.net_benefit, color=color, linewidth=1.8, alpha=0.9, label=f'{cls_name} vs rest')
		threshold_odds = curve.thresholds / (1.0 - curve.thresholds)
		ax.plot(
			curve.thresholds,
			curve.prevalence - (1.0 - curve.prevalence) * threshold_odds,
			color=color,
			linestyle=':',
			linewidth=1.0,
			label=f'All: {cls_name}',
		)

	y_min = min(float(np.min(v)) for v in y_values)
	y_max = max(float(np.max(v)) for v in y_values)
	pad = max(0.02, (y_max - y_min) * 0.05)
	ax.set_xlim(float(thresholds[0]), float(thresholds[-1]))
	ax.set_ylim(y_min - pad, y_max + pad)
	ax.set_xlabel('Threshold Probability')
	ax.set_ylabel('Net Benefit')
	ax.set_title(attribute.name)
	ax.legend(
		loc='upper center',
		bbox_to_anchor=(0.5, -0.18),
		ncol=2,
		fontsize='small',
		frameon=False,
	)


def plot_confusion_matrix(ax: Axes, targets: np.ndarray, predictions: np.ndarray, attribute: Attribute) -> None:
	classes = range(len(attribute.classes))
	cm = confusion_matrix(targets, predictions, labels=list(classes))

	im = ax.imshow(cm, cmap='Blues', aspect='equal', vmin=0, vmax=max(int(cm.max()), 1))
	vmax = float(im.get_clim()[1])
	for r in range(cm.shape[0]):
		for c in range(cm.shape[1]):
			val = int(cm[r, c])
			ax.text(c, r, f'{val:d}', ha='center', va='center', color='white' if val > 0.55 * vmax else 'black')

	ax.set_xticks(classes, labels=attribute.classes, rotation=35, ha='right')
	ax.set_yticks(classes, labels=attribute.classes)
	ax.set_xlabel('Predicted label')
	ax.set_ylabel('True label')
	ax.set_title(attribute.name)


def main(args: Args) -> None:
	for split in pd.read_csv(args.predictions_dir / 'sample_counts.csv')['split']:
		table = pd.read_csv(args.predictions_dir / f'{split}.csv')
		output = args.out_dir / split
		output.mkdir(parents=True, exist_ok=True)

		for attribute in ATTRIBUTES:
			figures = {name: plt.subplots(figsize=(6, 6), layout='constrained') for name in ('roc', 'dca', 'confusion_matrix')}
			targets = table[f'{attribute.task}_ground_truth'].to_numpy(dtype=np.int64) - attribute.first_label
			predictions = table[f'{attribute.task}_prediction'].to_numpy(dtype=np.int64) - attribute.first_label
			probabilities = np.asarray([json.loads(value) for value in table[f'{attribute.task}_class_probabilities']], dtype=np.float64)
			roc_ax = figures['roc'][1]
			plot_roc_curve(probabilities, targets, 'ovr', roc_ax, class_names=attribute.classes, title=attribute.name)
			roc_ax.legend(loc='lower right', fontsize='small', frameon=False)

			plot_dca(figures['dca'][1], probabilities, targets, attribute)
			plot_confusion_matrix(figures['confusion_matrix'][1], targets, predictions, attribute)

			# 每个属性单独保存 300 DPI 位图与可编辑矢量图。
			for name, (figure, ax) in figures.items():
				if name != 'confusion_matrix':
					ax.spines[['top', 'right']].set_visible(False)
				for extension in ('png', 'pdf'):
					figure.savefig(output / f'{attribute.task}_{name}.{extension}', dpi=300)
				plt.close(figure)
		print(f'Saved ROC, DCA and confusion matrices for {split}: {len(table)} images', flush=True)


if __name__ == '__main__':
	main(tyro.cli(Args))
