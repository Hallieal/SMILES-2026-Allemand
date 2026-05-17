# SMILES-2026 ZO Limited ResNet

This is my solution for the zero-order ResNet18/CIFAR100 project.

I changed only the files that the task allows:

- `zo_optimizer.py`
- `head_init.py`
- `augmentation.py`
- `train_data.py`

`validate.py` and `model.py` are included only so the repo can be run locally. During grading they can be replaced by the official versions.

Run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_validation.sh
```

This should create `results.json`. The first run downloads CIFAR100 and torchvision's pretrained ResNet18 weights.

The report is in `SOLUTION.md`.
