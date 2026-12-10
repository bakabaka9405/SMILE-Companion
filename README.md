# SMILE Companion

Research code for continued masked autoencoder pretraining, seven-attribute smile morphology classification, and multi-rater smile aesthetic rating. The classifier shares the first eleven Vision Transformer blocks and uses eight fusion tokens per attribute. The rating model uses a rank-16 factorized cumulative link model and averages the expected scores of 23 raters.

Training and evaluation use [Daisy](https://github.com/bakabaka9405/daisy).

## Installation

Use Python 3.13 and a CUDA-enabled PyTorch build. Create and activate a virtual environment, then install the dependencies from the repository root. The example uses the CUDA 13.0 PyTorch wheels.

```bash
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Configuration paths are relative to that directory, and run outputs are stored under `outputs/`.

## Data and initial weights

| Location | Input |
| --- | --- |
| `data/classification/images/` | Cropped FFHQ smile-region images. |
| `data/classification/labels.xlsx` | Header row, followed by one row per image: relative image filename and the seven integer labels in the order below. |
| `data/classification/split.csv` | Header row, followed by relative image filename and split name (`training`, `validation`, or `test`). Retain the study split and annotation-table order for the fixed 10% training subset. |
| `data/pretraining/images/` | 69,600 lower-face crops from FFHQ after holding out the 400 classification test images. |
| `data/ratings/images/` | Cropped smile images from CelebA, SCUT-FBP5500, and FFHQ. The filename stem matches the image key in the rating table. |
| `data/ratings/ratings.xlsx` | Sheet `ratings`, with an integer image key in column `ID`, the 23 anonymized rating columns in panel order, and a `source` column containing the dataset name (`CelebA`, `SCUT-FBP5500`, or `FFHQ`). Use integer ratings from 1 to 5. |
| `checkpoints/mae_pretrain_vit_base.pth` | [Official ImageNet-1K masked autoencoder checkpoint](https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth), including the decoder. ImageNet initialization controls load pretrained encoders through `timm`. |

The repository distributes source code and experiment configurations. Study images, annotations, per-image predictions, and trained study checkpoints are not distributed here.

| Attribute | Annotation codes |
| --- | --- |
| Smile line | 1 high, 2 medium, 3 low |
| Smile arc | 0 none, 1 upward, 2 straight, 3 downward |
| Posterior tooth display | 0 none, 1 canine, 2 first premolar, 3 second premolar, 4 first molar |
| Lower incisor display | 1 not exposed, 2 partially exposed, 3 fully exposed |
| Lower lip and incisal edge | 1 no contact, 2 slight contact, 3 covered |
| Upper lip curvature | 1 upward, 2 straight, 3 downward |
| Buccal corridor | 1 absent, 2 unilateral, 3 bilateral |

## Experiment configurations and evaluation

Prepare the lower-face crops from the [FFHQ](https://github.com/NVlabs/ffhq-dataset) PNG originals. The crop script uses the classification split to exclude its test images. The continued masked autoencoder pretraining configuration is `tasks/pretrain/imagenet_mae_ffhq.toml`.

```bash
python scripts/prepare_pretraining_crops.py --source data/ffhq_originals
```

The classification comparison uses `tasks/classification/branch.toml` for the eight-token and full patch-token branches, `tasks/classification/train_size_ablation.toml` for parallel linear heads, and `tasks/classification/single_task.toml` for independent attribute models. The encoder initialization comparison for the fusion classifier uses `tasks/classification/branch_init.toml`. These comparisons use 10% and 100% of the training split and seeds 42, 43, and 44.

The rank-16 factorized cumulative link model uses `tasks/ratings/multihead_clm_factor_r16.toml`. The comparisons use `tasks/ratings/methods.toml` for rating objectives, `tasks/ratings/factor_rank.toml` for interaction rank, and `tasks/ratings/pretrain_init.toml` for encoder initialization of the rank-16 model. The rating comparisons use three repetitions of five-fold cross-validation, stratified by image source and within-source panel mean quintile. Each fold uses the final epoch to predict its held-out images.

## Analysis

```bash
python scripts/export_results.py
python scripts/plot_classification_diagnostics.py
python scripts/profile_models.py
```

The results export aggregates the classification and rating comparisons and saves predictions for the held-out FFHQ test set. Clinical-category macro-F1 and AUROC exclude reference code 0 for smile arc and posterior tooth display; code-0 predictions on retained images count as errors. The ROC curves, decision curves and confusion matrices include all coded classes.

For spatial attribution, train `tasks/ratings/visualization.toml` to retain the five fold weights from the first repetition, then run `python scripts/export_heatmaps.py --section classification` and `python scripts/export_heatmaps.py --section ratings`. For the four-size reconstruction comparison, train `tasks/pretrain/unlabeled_scale.toml` and use the full-data checkpoint from `tasks/pretrain/imagenet_mae_ffhq.toml`, then run `python scripts/export_reconstruction.py`.
