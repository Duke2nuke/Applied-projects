# Day 44 — MLP from Scratch (Day B: AI/ML Python)

A multi-layer perceptron classifier implemented from scratch in numpy —
no ML library is used to train or predict. Forward pass, softmax +
cross-entropy loss, and backpropagation are all hand-written, with
mini-batch SGD + momentum, L2 weight decay, He initialisation, and
early stopping on a validation set. Trained on the handwritten-digits
dataset (1,797 8x8 images, 10 classes).

## Problem

Every ML course says "a neural network is just matrix multiplies and a
chain rule", but calling `MLPClassifier.fit()` never teaches you what
that actually means. The point of this project is to build the training
loop yourself — the forward pass, the gradient of softmax +
cross-entropy, the backward pass through a ReLU layer — and then check
your implementation against the real thing.

## Approach

- `mlp.py` — `MLPClassifier(hidden_sizes, lr, momentum, l2, batch_size,
  epochs, patience, seed)`. He initialisation keeps ReLU activations at
  unit variance. The output-layer gradient is the textbook
  `(softmax - one_hot) / n`; hidden layers get the gradient through the
  ReLU mask. Early stopping restores the best-validation-loss weights.
  `save()` / `load()` persist weights to a `.npz` file.
- `run.py` — loads `sklearn.datasets.load_digits` (scikit-learn is used
  only as a data loader and for the reference baselines — no sklearn
  code trains the MLP). Protocol: 60/20/20 train/val/test, seed 42,
  stratified; features standardised on the training set. Baselines on
  the same splits: majority class, logistic regression, and
  scikit-learn's `MLPClassifier` with the same 32-unit hidden layer.
- `test_mlp.py` — 12 tests, including a numerical gradient check
  (backprop gradients vs finite differences to 4 decimal places),
  softmax rows summing to 1, loss decreasing, overfitting a tiny
  subset to 100%, determinism with a fixed seed, early stopping
  truncating training, and a save/load round-trip.

## Results (actually run, 2026-12-09)

64 -> 32 (ReLU) -> 10 (softmax), lr 0.05, momentum 0.9, L2 1e-4,
batch 32, early stopped at epoch 21 of 100, trained in 0.2 s:

| model | test accuracy |
|---|---|
| Majority class | 0.1028 |
| Logistic regression | 0.9639 |
| scikit-learn `MLPClassifier` (32 hidden, 200 iters) | 0.9722 |
| **MLP from scratch** | **0.9750** |

Train accuracy 1.0000 (final train loss 0.0115, best val loss 0.1373) —
the model memorises the training set, which is expected for a small
network trained to convergence; the test number is what counts, and it
is essentially tied with sklearn's implementation, which is the point:
the hand-written backprop is correct. Weakest digit is 2 (0.9143);
digits 3, 5, 6, 7 are perfect on this test split.

## Limits

- Full-batch statistics only: no dropout, batch norm, or learning-rate
  schedule — the three things that would most improve a bigger network.
- `load_digits` is tiny (1,797 images) and clean; this says nothing
  about how the same code scales to MNIST-sized data or images.
- Training is plain Python loops over mini-batches — fine at this size,
  slow for anything large. No GPU support.
- Early stopping needs a validation set; without one it just runs all
  epochs (patience is ignored).

## How to run

```bash
pip install -r requirements.txt
python -m unittest test_mlp -v   # 12 tests
python run.py                    # trains, prints results, writes results.json + model.npz
```

`model.npz` is a local artefact of the run and is not needed to use the
code — retrain with `run.py` or import `MLPClassifier` from `mlp.py`
in your own script.

## 2-minute interview explainer

**Problem:** I wanted to understand neural-network training by building
it, not calling it — so I implemented an MLP from scratch in numpy and
proved it works by matching sklearn on handwritten digits.

**Approach:** a 64-32-10 network: He initialisation, ReLU hidden layer,
softmax output, cross-entropy loss. I derived the gradients by hand —
the output layer is `(softmax - one_hot) / n`, hidden layers backprop
through the ReLU mask — and trained with mini-batch SGD plus momentum,
L2 decay, and early stopping on a validation set, restoring the best
weights.

**Results:** 97.5% test accuracy on digits, vs 97.2% for sklearn's own
MLP with the same architecture and 96.4% for logistic regression — the
hand-written backprop is correct. It trains in 0.2 seconds and
overfits the training set, which I report honestly.

**Limits:** no dropout, batch norm, or learning-rate schedule; the
dataset is tiny and clean; and the training loop is plain Python, so
it would be slow on anything MNIST-sized. The next step would be
adding dropout and testing on a harder dataset.
