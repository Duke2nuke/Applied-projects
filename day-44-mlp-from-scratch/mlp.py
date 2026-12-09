"""A multi-layer perceptron (MLP) classifier implemented from scratch in numpy.

No ML library is used to train or predict: forward pass, softmax +
cross-entropy loss, and backpropagation are all hand-written. The only
numpy operations are matrix multiplication and element-wise functions.

Architecture: input -> [ReLU hidden layers] -> softmax output.
Training: mini-batch SGD with momentum, L2 weight decay, and early
stopping on a validation set.
"""

import numpy as np


def _relu(z):
    return np.maximum(0.0, z)


def _relu_grad(z):
    return (z > 0).astype(float)


def _softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _one_hot(y, n_classes):
    out = np.zeros((y.shape[0], n_classes))
    out[np.arange(y.shape[0]), y] = 1.0
    return out


class MLPClassifier:
    """Feed-forward MLP for classification, trained by backpropagation.

    Parameters
    ----------
    hidden_sizes : tuple of int, e.g. (32,) or (64, 32)
    lr : learning rate for SGD.
    momentum : momentum coefficient (0 disables momentum).
    l2 : L2 weight-decay strength (applied to weights, not biases).
    batch_size : mini-batch size.
    epochs : maximum number of passes over the training data.
    patience : epochs without validation-loss improvement before early
        stopping; None disables early stopping.
    seed : random seed for weight initialisation and shuffling.
    """

    def __init__(self, hidden_sizes=(32,), lr=0.05, momentum=0.9, l2=1e-4,
                 batch_size=32, epochs=100, patience=10, seed=42):
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one layer")
        if lr <= 0:
            raise ValueError("lr must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.hidden_sizes = tuple(hidden_sizes)
        self.lr = lr
        self.momentum = momentum
        self.l2 = l2
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.weights_ = None
        self.biases_ = None
        self.classes_ = None
        self.history_ = {"train_loss": [], "val_loss": []}
        self.n_epochs_run_ = 0

    # -- initialisation -------------------------------------------------
    def _init_params(self, n_features, n_classes, rng):
        sizes = [n_features] + list(self.hidden_sizes) + [n_classes]
        weights, biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation: keeps ReLU activations at unit variance.
            limit = np.sqrt(2.0 / fan_in)
            weights.append(rng.normal(0.0, limit, size=(fan_in, fan_out)))
            biases.append(np.zeros(fan_out))
        return weights, biases

    # -- forward / backward ---------------------------------------------
    def _forward(self, X, weights, biases):
        """Return (activations, pre-activations); activations[0] is X."""
        activations = [X]
        pre_activations = []
        for W, b in zip(weights[:-1], biases[:-1]):
            z = activations[-1] @ W + b
            pre_activations.append(z)
            activations.append(_relu(z))
        z = activations[-1] @ weights[-1] + biases[-1]
        pre_activations.append(z)
        activations.append(_softmax(z))
        return activations, pre_activations

    def _loss(self, probs, y_onehot, weights):
        n = y_onehot.shape[0]
        ce = -np.sum(y_onehot * np.log(np.clip(probs, 1e-12, 1.0))) / n
        reg = 0.5 * self.l2 * sum(np.sum(W * W) for W in weights)
        return ce + reg

    def _gradients(self, X, y_onehot, weights, biases):
        activations, pre_activations = self._forward(X, weights, biases)
        n = X.shape[0]
        grads_w = [None] * len(weights)
        grads_b = [None] * len(biases)
        # dL/dz of the output layer: (softmax - one_hot) / n
        delta = (activations[-1] - y_onehot) / n
        for i in reversed(range(len(weights))):
            grads_w[i] = activations[i].T @ delta + self.l2 * weights[i]
            grads_b[i] = np.sum(delta, axis=0)
            if i > 0:
                delta = (delta @ weights[i].T) * _relu_grad(pre_activations[i - 1])
        return grads_w, grads_b

    # -- training --------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2:
            raise ValueError("X must be 2D")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        classes = np.unique(y)
        if classes.min() < 0 or classes.max() >= len(classes):
            raise ValueError("y must be class labels 0..n_classes-1")
        n_classes = len(classes)
        rng = np.random.default_rng(self.seed)
        weights, biases = self._init_params(X.shape[1], n_classes, rng)
        velocities_w = [np.zeros_like(W) for W in weights]
        velocities_b = [np.zeros_like(b) for b in biases]
        y_onehot = _one_hot(y, n_classes)
        val_onehot = None
        if X_val is not None:
            val_onehot = _one_hot(np.asarray(y_val, dtype=int), n_classes)

        best_val_loss = np.inf
        best_weights = best_biases = None
        epochs_no_improve = 0
        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(self.epochs):
            perm = rng.permutation(X.shape[0])
            for start in range(0, X.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                gw, gb = self._gradients(X[idx], y_onehot[idx], weights, biases)
                for i in range(len(weights)):
                    velocities_w[i] = (self.momentum * velocities_w[i]
                                       - self.lr * gw[i])
                    velocities_b[i] = (self.momentum * velocities_b[i]
                                       - self.lr * gb[i])
                    weights[i] += velocities_w[i]
                    biases[i] += velocities_b[i]
            train_loss = self._loss(
                self._forward(X, weights, biases)[0][-1], y_onehot, weights)
            self.history_["train_loss"].append(train_loss)
            self.n_epochs_run_ = epoch + 1
            if X_val is not None:
                val_loss = self._loss(
                    self._forward(X_val, weights, biases)[0][-1],
                    val_onehot, weights)
                self.history_["val_loss"].append(val_loss)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_weights = [W.copy() for W in weights]
                    best_biases = [b.copy() for b in biases]
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if self.patience is not None and \
                            epochs_no_improve >= self.patience:
                        break

        if best_weights is not None:
            weights, biases = best_weights, best_biases
        self.weights_, self.biases_ = weights, biases
        self.classes_ = classes
        return self

    # -- prediction ------------------------------------------------------
    def predict_proba(self, X):
        if self.weights_ is None:
            raise ValueError("model is not fitted yet")
        X = np.asarray(X, dtype=float)
        return self._forward(X, self.weights_, self.biases_)[0][-1]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # -- persistence -----------------------------------------------------
    def save(self, path):
        np.savez(path, *self.weights_,
                 **{f"b{i}": b for i, b in enumerate(self.biases_)},
                 classes=self.classes_,
                 hidden_sizes=np.array(self.hidden_sizes))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        n_layers = len([k for k in data.files if k.startswith("arr_")])
        weights = [data[f"arr_{i}"] for i in range(n_layers)]
        biases = [data[f"b{i}"] for i in range(n_layers)]
        model = cls(hidden_sizes=tuple(int(v) for v in data["hidden_sizes"]))
        model.weights_, model.biases_ = weights, biases
        model.classes_ = data["classes"]
        return model
