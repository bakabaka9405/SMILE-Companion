"""汇总分类和评分运行，并导出 FFHQ 测试集的逐图像分类结果。"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import tyro

from daisy.metrics import expected_score, pc_score, rps_score
from daisy.metrics.auroc import compute_multiclass_roc_curves
from daisy.task import import_files, load_run_configs, open_run
from daisy.task.runtime import format_output_path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = Path('outputs/experiments')
import_files([ROOT / 'src/smile_companion/classification/task.py', ROOT / 'src/smile_companion/ratings/task.py'])

from smile_companion.classification.config import MultiTaskClassificationConfig  # noqa: E402
from smile_companion.classification.evaluation import ClassificationPredictions, MultiTaskClassificationRun  # noqa: E402
from smile_companion.classification.feeders import SmileSheetParams  # noqa: E402
from smile_companion.ratings.config import RatingsConfig  # noqa: E402
from smile_companion.ratings.evaluation import RatingsRun, SCALE, compute_metrics  # noqa: E402


@dataclass(frozen=True, slots=True)
class Args:
	exp: Path = EXPERIMENTS
	out: Path = Path('outputs/results')


def run_directories(exp: Path, *task_files: str) -> list[Path]:
	"""按保留的任务配置定位运行目录。"""
	paths = []
	for task_file in task_files:
		for loaded in load_run_configs(ROOT / 'tasks' / task_file):
			config = cast(MultiTaskClassificationConfig | RatingsConfig, loaded)
			path = format_output_path(config.output.save_path, config)
			paths.append(exp / path.relative_to(EXPERIMENTS))
	return sorted(paths)


def classification_metrics(args: Args) -> None:
	"""按方法、标注比例与随机种子汇总论文的分类运行。"""
	rows = []
	for directory in run_directories(
		args.exp, 'classification/branch.toml', 'classification/branch_init.toml',
		'classification/train_size_ablation.toml', 'classification/single_task.toml',
	):
		path = directory / 'test_metrics.json'
		if not path.is_file():
			continue
		run = open_run(directory, MultiTaskClassificationRun)
		for task, values in run.test_metrics.items():
			rows.append(
				{
					'group': directory.parent.name,
					'method': run.config.run_id or run.config.task_id,
					'train_ratio': run.config.train_ratio,
					'seed': run.config.training.seed,
					'task': task,
					'source': path.relative_to(args.exp).as_posix(),
					**values,
				}
			)
	df = pd.DataFrame(rows)
	output = args.out / 'metrics'
	output.mkdir(parents=True, exist_ok=True)
	df.to_csv(output / 'classification_runs.csv', index=False, encoding='utf-8-sig')
	keys = ['group', 'method', 'train_ratio', 'task']
	metrics = df.columns.drop([*keys, 'seed', 'source']).tolist()
	summary = df.groupby(keys)[metrics].agg(['mean', 'std'])
	summary.columns = ['_'.join(column) for column in summary.columns]
	summary['n_seeds'] = df.groupby(keys)['seed'].nunique()
	summary.to_csv(output / 'classification_summary.csv', encoding='utf-8-sig')
	# 先对同一种子的七个独立模型取属性平均，再统计种子间波动。
	independent = df[(df['group'] == 'single_task') & (df['task'] == 'average')]
	per_seed = independent.groupby(['train_ratio', 'seed'])[metrics].mean()
	combined = per_seed.groupby('train_ratio').agg(['mean', 'std'])
	combined.columns = ['_'.join(column) for column in combined.columns]
	combined.to_csv(output / 'independent_classification_summary.csv', encoding='utf-8-sig')


def ratings_metrics(args: Args) -> None:
	"""从各重复的折外预测重新计算均分、一致性、逐评分者及概率分布指标。"""
	rows = []
	for directory in run_directories(
		args.exp, 'ratings/methods.toml', 'ratings/multihead_clm_factor_r16.toml',
		'ratings/factor_rank.toml', 'ratings/pretrain_init.toml',
	):
		path = directory / 'predictions.npz'
		if not path.is_file():
			continue
		run = open_run(directory, RatingsRun)
		z = run.predictions
		values = compute_metrics(z, z['ratings'], z['sources'], z['rater_idx'])
		differences = z['pred_mean'] - z['ratings'].mean(axis=1)
		bias = float(differences.mean())
		difference_sd = float(differences.std(ddof=1))
		values.update(
			mean_bias=bias,
			difference_sd=difference_sd,
			lower_limit_of_agreement=bias - 1.96 * difference_sd,
			upper_limit_of_agreement=bias + 1.96 * difference_sd,
		)
		if 'probs' in z:
			truth = z['ratings'][:, z['rater_idx']].astype(np.float64)
			expected = expected_score(z['probs'], SCALE)
			values.update(
				{
					'rps': float(rps_score(truth.astype(np.int64) - 1, z['probs'])),
					'rater_pc': float(np.mean([pc_score(truth[:, j], expected[:, j]) for j in range(truth.shape[1])])),
				}
			)
		for name, value in run.metrics['oof'].items():
			np.testing.assert_allclose(values[name], value, rtol=1e-6, atol=1e-7, err_msg=str(path))
		rows.append({'method': directory.parent.name, 'repeat': run.config.protocol.fold_seed, 'source': path.relative_to(args.exp).as_posix(), **values})
	df = pd.DataFrame(rows)
	df.to_csv(args.out / 'metrics/ratings_runs.csv', index=False, encoding='utf-8-sig')
	metrics = df.columns.drop(['method', 'repeat', 'source']).tolist()
	summary = df.groupby('method')[metrics].agg(['mean', lambda x: x.std(ddof=0)])
	summary.columns = [f'{metric}_{"mean" if stat == "mean" else "std"}' for metric, stat in summary.columns]
	summary['n_repeats'] = df.groupby('method')['repeat'].nunique()
	summary.to_csv(args.out / 'metrics/ratings_summary.csv', encoding='utf-8-sig')


def prediction_table(predictions: ClassificationPredictions, params: SmileSheetParams) -> pd.DataFrame:
	"""使用标注表原编码导出真值、预测与完整类别概率。"""
	columns: dict[str, object] = {'file_name': [path.name for path in predictions.files]}
	for task, values in predictions.tasks.items():
		offset = params.targets[task].offset
		columns[f'{task}_ground_truth'] = values.targets.numpy() - offset
		columns[f'{task}_prediction'] = values.predictions.numpy() - offset
		probabilities = cast(torch.Tensor, values.probabilities).numpy()
		columns[f'{task}_prediction_probability'] = probabilities.max(axis=1)
		columns[f'{task}_class_probabilities'] = [json.dumps(row) for row in probabilities.tolist()]
	return pd.DataFrame(columns)


def export_predictions(args: Args) -> None:
	"""核对已存概率的指标与原始样本顺序，导出 FFHQ 测试集预测。"""
	run = open_run(args.exp / 'branch/tokens8_depth1_train1.0_seed42', MultiTaskClassificationRun)
	params = cast(SmileSheetParams, run.config.dataset.params)
	split = 'FFHQ'
	predictions = run.test_predictions
	dataset = run.datasets['test']
	labels = cast(list[dict[str, int]], dataset.labels)
	assert len(dataset) == 400
	assert predictions.files == list(dataset.file_paths)
	assert len(set(predictions.files)) == len(predictions.files)
	for task, values in predictions.tasks.items():
		np.testing.assert_array_equal(values.targets.numpy(), [label[task] for label in labels])

	metrics = predictions.metrics(run.config.evaluation.test_metrics)
	stored = run.test_metrics
	metric_rows = []
	for task, values in metrics.items():
		for name, value in values.items():
			np.testing.assert_allclose(value, stored[task][name], rtol=1e-6, atol=1e-7, err_msg=f'{split}/{task}/{name}')

		# 临床口径仅排除真值为 0 的样本，保留其余样本的全部类别概率。
		prediction = predictions.tasks[task]
		targets = prediction.targets.numpy()
		predicted_labels = prediction.predictions.numpy()
		probabilities = cast(torch.Tensor, prediction.probabilities).numpy()
		first_class = 0
		if task in ('smile_arc', 'posterior_tooth_display'):
			eligible = targets != 0
			targets, predicted_labels, probabilities = targets[eligible], predicted_labels[eligible], probabilities[eligible]
			first_class = 1
		classes = list(range(first_class, run.num_classes[task]))
		curves = compute_multiclass_roc_curves(targets, probabilities, mode='ovr')
		metric_rows.append(
			{
				'split': split, 'task': task, **values,
				'n_eligible': len(targets),
				'clinical_macro_f1': float(f1_score(targets, predicted_labels, labels=classes, average='macro', zero_division=0)),
				'clinical_auroc': float(np.mean([curves[f'class_{index}'].auc for index in classes])),
			}
		)

	output = args.out / 'predictions'
	output.mkdir(parents=True, exist_ok=True)
	table = prediction_table(predictions, params)
	counts = pd.DataFrame([{'split': split, 'n_images': len(table), 'source': (run.run_dir / 'test_predictions.npz').relative_to(args.exp).as_posix()}])
	table.to_csv(output / f'{split}.csv', index=False, encoding='utf-8-sig')
	with pd.ExcelWriter(output / 'classification_predictions.xlsx') as writer:
		table.to_excel(writer, sheet_name=split, index=False)
		counts.to_excel(writer, sheet_name='sample_counts', index=False)
		pd.DataFrame({'task': list(params.targets), 'annotation_column_and_class_definitions': pd.read_excel(params.sheet).columns[1:8]}).to_excel(
			writer, sheet_name='class_codes', index=False
		)
	counts.to_csv(output / 'sample_counts.csv', index=False, encoding='utf-8-sig')
	metric_table = pd.DataFrame(metric_rows)
	metric_table.to_csv(args.out / 'metrics/internal_classification.csv', index=False, encoding='utf-8-sig')
	print(counts.to_string(index=False))
	mean_f1 = metric_table['clinical_macro_f1'].mean()
	mean_auroc = metric_table['clinical_auroc'].mean()
	print(f'{split} clinical-category means across attributes: macro-F1={mean_f1:.4f}, AUROC={mean_auroc:.4f}')


def main(args: Args) -> None:
	classification_metrics(args)
	ratings_metrics(args)
	export_predictions(args)
	print(f'Saved metrics and per-image predictions to {args.out}')


if __name__ == '__main__':
	main(tyro.cli(Args))
