"""多任务分类任务执行器，由 task 文件 imports 导入注册。"""

from __future__ import annotations

from pathlib import Path
import time
from typing import ClassVar

import torch

from daisy.method.classification import create_criterion
from daisy.method.multihead_classification import MultiHeadClassificationMethod
from daisy.task import RunContext, register_task
from daisy.training import BestModel, CosineAnnealingLR, CSVLog, Eval, RichEpochPrint, Trainer, make_best_export
from daisy.util import resolve_lr, set_global_seed, to_2tuple
from daisy.util.data import make_dataloader
from daisy.util.transform import get_rectangle_train_transform
from .method import build_lrd_optimizer, create_training_model
from .config import MultiTaskClassificationConfig, val_metric_names
from .evaluation import MultiTaskClassificationRun


@register_task('multitask_classification')
class MultiTaskClassificationTask:
	"""多任务分类任务"""

	config_type: ClassVar = MultiTaskClassificationConfig

	def __init__(self, config: MultiTaskClassificationConfig) -> None:
		self.config = config

	def run(self, ctx: RunContext) -> None:
		"""执行多任务分类训练任务"""
		# 初始化运行环境与计算学习率
		config = self.config
		device = ctx.device
		training_cfg = config.training
		eval_cfg = config.evaluation
		output_path = ctx.output_dir
		if training_cfg.seed is not None:
			set_global_seed(training_cfg.seed)
		(output_path / 'test_metrics.json').unlink(missing_ok=True)

		# 解析学习率：blr 按有效批大小换算，与 lr 二选一
		resolved_lr = resolve_lr(training_cfg.batch_size, training_cfg.accum_iter, lr=training_cfg.lr, blr=training_cfg.blr)
		print(f'Effective batch size: {training_cfg.batch_size * training_cfg.accum_iter}, Learning rate: {resolved_lr:.2e}')

		# 加载多任务数据集并校验划分与标签范围
		print('\nLoading dataset...')
		run = MultiTaskClassificationRun(output_path, config, device)
		num_classes_mapping = run.num_classes
		datasets = run.datasets

		# 只保留指定任务的标签与分类头
		if config.targets is not None:
			print(f'Targets: {config.targets}')
		train_dataset = datasets['train']
		val_dataset = datasets['val']
		test_dataset = datasets.get('test')

		print(f'Train samples: {len(train_dataset)}')
		print(f'Val samples: {len(val_dataset)}')
		if test_dataset is not None:
			print(f'Test samples: {len(test_dataset)}')

		# 配置数据集增强变换
		transform_cfg = training_cfg.transform
		train_transform = get_rectangle_train_transform(input_size=config.model.img_size, mean=transform_cfg.mean, std=transform_cfg.std)

		train_dataset.setTransform(train_transform)

		# 创建共享 backbone 与多任务头
		print('\nCreating model...')
		model = create_training_model(config.model, num_classes_mapping).to(device)
		if training_cfg.compile_backend is not None:
			model.compile(backend=training_cfg.compile_backend)
		run.model = model
		print(f'Model: {config.model.name}, tasks: {len(num_classes_mapping)}, heads: {type(model).__name__}')

		criterion = create_criterion(False, training_cfg.smoothing)

		# 构建多任务分类方法并作为核心插件装配训练器
		method = MultiHeadClassificationMethod(
			model,
			criterion,
			lr=resolved_lr,
			weight_decay=training_cfg.weight_decay,
		)
		trainer = Trainer(
			device=device,
			use_amp=training_cfg.use_amp,
			accum_iter=training_cfg.accum_iter,
			clip_grad=training_cfg.max_norm if training_cfg.clip_grad else None,
		)
		trainer.use(method)

		# layer-wise lr decay 时以自定义优化器覆盖方法默认的 AdamW
		if training_cfg.layer_decay is not None:
			trainer.optimizer = build_lrd_optimizer(
				model,
				resolved_lr,
				training_cfg.weight_decay,
				layer_decay=training_cfg.layer_decay,
				is_cuda=device.type == 'cuda',
			)

		train_workers, _ = to_2tuple(training_cfg.num_workers)

		train_loader = make_dataloader(
			train_dataset,
			training_cfg.batch_size,
			device,
			shuffle=True,
			drop_last=True,
			num_workers=train_workers,
		)
		val_loader = run.loader('val')
		tasks = list(num_classes_mapping)
		metric_names = val_metric_names(tasks, eval_cfg)

		# 训练期验证：各任务指标与平均指标，取值顺序同 val_metric_names
		def eval_fn(active_trainer: Trainer) -> dict[str, float]:
			task_metrics = method.evaluate(active_trainer, val_loader, eval_cfg.val_metrics)
			values = [task_metrics[t][m] for t in tasks for m in eval_cfg.val_metrics]
			values += [sum(task_metrics[t][m] for t in tasks) / len(tasks) for m in eval_cfg.average_metrics]
			return dict(zip(metric_names, values, strict=True))

		# 配置并挂载训练插件（Eval 先注册，确保指标先于依赖它的插件生成）
		if training_cfg.use_scheduler:
			trainer.use(
				CosineAnnealingLR(
					lr=resolved_lr,
					min_lr=training_cfg.min_lr,
					warmup_epochs=training_cfg.warmup_epochs,
					per_iteration=training_cfg.per_iteration,
				)
			)

		trainer.use(Eval(eval_fn=eval_fn))

		best: BestModel | None = None
		if config.output.save_best:
			best = BestModel(
				watch_metric=f'val/{eval_cfg.watch_metric}',
				mode=eval_cfg.watch_mode,
				export=make_best_export(
					output_path / 'best_model.pth',
					config.output.best_export,
					debounce_seconds=config.output.best_export_debounce_seconds,
				),
			)
			trainer.use(best)

		watch_keys = ['optim/lr', 'train/loss'] + [f'val/{name}' for name in metric_names]
		if config.output.log:
			log_path = output_path / 'logs' / f'log_{time.strftime("%Y%m%d_%H%M%S")}.csv'
			trainer.use(CSVLog(log_path=log_path, watch=watch_keys))
		trainer.use(RichEpochPrint(watch=watch_keys))

		# 执行训练
		print('\nStarting training...')
		trainer.fit(train_loader, epochs=training_cfg.epochs)

		# 加载最佳模型并在测试集上评估
		if best is not None:
			best.restore(model)

		print('\n=== Test evaluation ===')
		if test_dataset is None or len(test_dataset) == 0:
			print('Test dataset is empty, skipping final test evaluation.')
		else:
			for name, values in run.evaluate('test', output_path).items():
				print(f'  {name}: ' + ', '.join(f'{k.capitalize()}={v:.4f}' for k, v in values.items()))

	@classmethod
	def open_run(cls, run_dir: Path, config: MultiTaskClassificationConfig, device: torch.device) -> MultiTaskClassificationRun:
		return MultiTaskClassificationRun(run_dir, config, device)
