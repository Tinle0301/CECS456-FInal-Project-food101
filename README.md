# Food-101 Image Classification: CNN from Scratch vs. Transfer Learning

CECS 456 Machine Learning project (Project 4). We classify food photos from a 20-class subset of
[Food-101](https://www.kaggle.com/datasets/dansbecker/food-101) and compare two models:

| Model | Owner | Notebook |
|---|---|---|
| CNN trained from scratch (4 conv blocks, 1.18M parameters) | Trung Le | `1_scratch_cnn.ipynb`, `1b_scratch_experiments.ipynb` |
| ResNet-50 pretrained on ImageNet, fine-tuned | Trong Le | `2_transfer_resnet50.ipynb` |

Both models use the same 20 classes, the same train/validation/test split
(600 / 150 / 250 images per class, seed 42) and the same training and evaluation code in `common.py`.

## Results (test set, 5,000 images)

| Model | Loss | Accuracy | Precision | Recall | F1 (macro) | Training time (T4) |
|---|---|---|---|---|---|---|
| Scratch CNN (50 epochs) | 0.5973 | 0.8128 | 0.8126 | 0.8128 | 0.8122 | 57.7 min |
| ResNet-50 (transfer learning) | 0.3898 | 0.8762 | 0.8783 | 0.8762 | 0.8768 | 18.6 min |

## How to run

**Google Colab (recommended, GPU):** open a notebook from this repo in Colab
(File → Open notebook → GitHub → `Tinle0301/food101-cecs456`), choose Runtime → Change runtime type → T4 GPU,
and run all cells. The first cell clones the repo and installs the requirements.

**Locally:** Python 3.10+.

```bash
git clone https://github.com/Tinle0301/food101-cecs456.git
cd food101-cecs456
pip install -r requirements.txt
jupyter notebook
```

When running locally, skip the first (Colab setup) cell of each notebook.

**Data:** no manual download is needed. The first notebook you run downloads Food-101 (~5 GB) into `data/`
with `torchvision.datasets.Food101` and writes `split.json` (the shared split). If you already have Food-101
from Kaggle, put the folder containing `images/` and `meta/` under `data/`.

**Order:**

1. `1_scratch_cnn.ipynb`: scratch CNN baseline (30 epochs, ~35 min on a T4) → `results/scratch/`
2. `1b_scratch_experiments.ipynb`: three experiments, each changing one setting: no augmentation,
   learning rate 3e-3, and 50 epochs (final scratch model, ~2 h in total) → `results/scratch_noaug/`,
   `results/scratch_lr3e-3/`, `results/scratch_e50/`
3. `2_transfer_resnet50.ipynb`: ResNet-50, 3 epochs training the new head + 7 epochs fine-tuning `layer4`
   (~20 min) → `results/transfer/`
4. `3_compare_results.ipynb`: Table 1, validation curves and most-confused pairs for `scratch_e50` vs `transfer`

Set `QUICK_TEST = True` in a notebook to check that everything runs on a small subset first.
A quick test writes to the same `results/` folders, so run `git checkout results/` afterwards to restore the
saved results before running `3_compare_results.ipynb`.
Each run saves `history.json` (per-epoch loss, accuracy, macro-F1) and `test_metrics.json`; the best
weights (`best.pt`) are chosen by validation macro-F1 and are not committed. The saved results are already in
`results/`, so `3_compare_results.ipynb` can be run without retraining.

## Files

| File | Contents |
|---|---|
| `common.py` | Classes, split, data loaders and augmentation, training loop, evaluation, plots |
| `1_scratch_cnn.ipynb` | Scratch CNN model and baseline run |
| `1b_scratch_experiments.ipynb` | Scratch CNN experiments |
| `2_transfer_resnet50.ipynb` | ResNet-50 transfer learning |
| `3_compare_results.ipynb` | Comparison of the two final models |
| `results/` | Saved learning curves and test metrics for every run |

## Contributions

- **Trung Le:** shared code (`common.py`), scratch CNN, its experiments, comparison notebook.
- **Trong Le:** ResNet-50 transfer-learning model, two-stage fine-tuning and its training run.

## References

- Bossard, Guillaumin & Van Gool (2014). Food-101: Mining Discriminative Components with Random Forests. ECCV.
- He, Zhang, Ren & Sun (2016). Deep Residual Learning for Image Recognition. CVPR.
- Pretrained weights: torchvision `ResNet50_Weights.IMAGENET1K_V2`. Code: PyTorch, torchvision, scikit-learn, matplotlib.
