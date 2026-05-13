# EuroSAT Three-Layer MLP From Scratch

This project implements the coursework end to end without PyTorch, TensorFlow, JAX, or any other automatic-differentiation framework.

## Requirement Coverage

- Data loading and preprocessing: `mlp_eurosat/data.py`
- Manual automatic differentiation and backpropagation: `mlp_eurosat/autograd.py`
- Three-layer MLP model definition: `mlp_eurosat/model.py`
- SGD, cross-entropy, L2 regularization, learning-rate decay, best-checkpoint saving: `mlp_eurosat/train.py`, `mlp_eurosat/optim.py`
- Hyperparameter search: `mlp_eurosat/search.py`, `run_search.py`
- Test evaluation, confusion matrix, error gallery: `mlp_eurosat/evaluate.py`, `run_evaluate.py`
- Curves, first-layer weight visualization, PDF report assembly: `mlp_eurosat/visualize.py`, `mlp_eurosat/report.py`, `run_report.py`

## 1. Gradient Check

```bash
python3 run_gradcheck.py
```

## 2. Train a Model

```bash
python3 run_train.py \
  --epochs 20 \
  --hidden-dim 128 \
  --learning-rate 0.05 \
  --weight-decay 0.0001 \
  --activation relu \
  --output-dir outputs/train_default
```

Training exports:

- `best_model.npz`
- `history.json`
- `splits.json`
- `figures/loss_curve.png`
- `figures/val_accuracy_curve.png`
- `figures/first_layer_weights.png`

Saved model weights:

- `outputs/train_default/best_model.npz`

## 3. Grid Search

```bash
python3 run_search.py \
  --epochs 8 \
  --learning-rates 0.02,0.05 \
  --hidden-dims 64,128 \
  --weight-decays 0.0001,0.0005 \
  --activations relu,tanh \
  --output-dir outputs/search_default
```

Search exports:

- `search_results.json`
- `search_results.csv`
- `best_trial.json`
- one subfolder per trial, each with its own checkpoint and training history

## 4. Evaluate the Best Checkpoint

```bash
python3 run_evaluate.py \
  --checkpoint outputs/train_default/best_model.npz \
  --splits outputs/train_default/splits.json \
  --output-dir outputs/eval_default
```

Evaluation exports:

- `test_metrics.json`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `misclassified.json`
- `error_gallery.png`

The command also prints test accuracy and the numeric confusion matrix in the terminal.

## 5. Generate Report Tables and Figures

```bash
python3 scripts/generate_report_assets.py
```

This creates table images/CSVs and a model-structure figure under `outputs/report_assets`.
