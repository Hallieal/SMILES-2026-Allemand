# SMILES-2026 ZO Limited ResNet — solution

## How to run

I used the standard project entrypoint and did not change `validate.py` or `model.py`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run validation:

```bash
python validate.py \
  --data_dir ./data \
  --batch_size 32 \
  --n_batches 32 \
  --output results.json \
  --seed 42
```

The first run downloads CIFAR100 and the pretrained ResNet18 weights from torchvision. The file to submit is `results.json`; the main number is `val_accuracy_top1_finetuned`.

## Final idea

The budget is very small, so I did not try to train the whole model. A random 100-class head is too bad, and zero-order updates on `fc.weight` are too noisy because it has 51200 parameters. My final version is based on a simpler idea:

1. initialize the new CIFAR100 head from similar ImageNet classes;
2. then use zero-order optimization only for `fc.bias`.

In `head_init.py` I load the ImageNet ResNet18 classifier and copy rows from its last layer when an ImageNet class name looks close to the CIFAR100 class. For example, CIFAR100 classes like `bear`, `bee`, `bicycle`, `bus`, `crocodile`, `elephant`, `lion`, `motorcycle`, `tiger`, `train`, etc. have useful ImageNet matches. If I do not find a safe match, I leave the row from a small orthogonal initialization. I set the bias to zero because ImageNet class priors are not useful for balanced CIFAR100.

In `zo_optimizer.py` I use SPSA-style two-sided finite differences. Each direction perturbs all selected parameters at once, so it is much cheaper than coordinate-wise finite differences. I average 4 random Rademacher directions per step. The update is Adam-like with clipping. I also added a simple rollback: if the update makes the loss on the same batch worse, I undo it and slightly reduce the learning rate.

In `train_data.py` I use 80 images per class, so the train subset has 8000 samples. This is under the 8192 budget and keeps the subset balanced. In `augmentation.py` I use only mild augmentation: resize, random crop, horizontal flip, small color jitter, and low-probability random erasing. I avoided stronger augmentation because it makes finite-difference loss comparisons noisier.

## What helped most

The biggest part is the head initialization. It gives the model meaningful class directions before any training. After that, changing only `fc.bias` is a small and stable problem for zero-order optimization. The balanced subset and rollback are smaller improvements, but they make short runs less random.

## Things I tried or considered

I first considered optimizing both `fc.weight` and `fc.bias`. This is the most obvious choice, but the estimated gradient was too noisy for this budget. Even one random SPSA direction in a 51200-dimensional weight matrix can move many useful transferred weights in bad directions.

I also considered coordinate-wise finite differences, but it is completely too expensive here. Even for the last layer it would need thousands of loss evaluations.

I did not unfreeze ResNet blocks. The backbone has many more parameters than the head, and with a black-box optimizer I expected this to be worse than just calibrating the classifier.

I also avoided heavy augmentation. For normal gradient training it might help, but here it changes the loss too much between nearby parameter values.
