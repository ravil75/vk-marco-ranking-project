"""Small CPU reranker trained with a query-level softmax over candidates."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ListwiseMLP:
    mean: np.ndarray
    scale: np.ndarray
    weights: list

    @classmethod
    def initialize(cls, x, rng, width=48):
        mean = x.mean(axis=0)
        scale = np.maximum(x.std(axis=0), 0.01)
        inputs = x.shape[1]
        weights = [
            (rng.standard_normal((inputs, width)) * np.sqrt(2 / inputs)).astype("float32"),
            np.zeros(width, dtype="float32"),
            (rng.standard_normal(width) * 0.01).astype("float32"),
        ]
        return cls(mean, scale, weights)

    def normalize(self, values):
        return np.clip((values - self.mean) / self.scale, -8, 8)

    def forward(self, normalized):
        input_weights, hidden_bias, output_weights = self.weights
        hidden = np.maximum(normalized @ input_weights + hidden_bias, 0)
        return hidden, hidden @ output_weights

    def predict(self, values):
        return self.forward(self.normalize(values))[1]

    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, **{
            f"weights{i}": value for i, value in enumerate(self.weights)
        })

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["mean"], data["scale"], [data[f"weights{i}"] for i in range(3)])


def query_batches(groups, rng, batch_size):
    order = rng.permutation(len(groups))
    for start in range(0, len(groups), batch_size):
        batch = [groups[i] for i in order[start:start + batch_size]]
        width = max(map(len, batch))
        rows = np.zeros((len(batch), width), dtype=np.int64)
        valid = np.arange(width)[None, :] < np.array(list(map(len, batch)))[:, None]
        rows[valid] = np.concatenate(batch)
        yield rows, valid


def fit_neural(x, labels, groups, rng, epochs, dev_score=None, patience=5):
    model = ListwiseMLP.initialize(x, rng)
    x = model.normalize(x)
    gains = np.exp2(labels.astype("float32")) - 1
    moments = [np.zeros_like(weight) for weight in model.weights]
    velocities = [np.zeros_like(weight) for weight in model.weights]
    step = 0
    best_score = -np.inf
    best_epoch = 0
    best_weights = None
    for epoch in range(1, epochs + 1):
        for rows, valid in query_batches(groups, rng, batch_size=64):
            inputs = x[rows.ravel()]
            hidden, scores = model.forward(inputs)
            logits = np.where(valid, scores.reshape(rows.shape), -np.inf)
            direction = np.exp(logits - logits.max(axis=1, keepdims=True))
            direction /= direction.sum(axis=1, keepdims=True)

            target = np.where(valid, gains[rows], 0)
            total = target.sum(axis=1, keepdims=True)
            direction -= target / np.maximum(total, 1)
            direction *= total > 0
            gradient = direction.ravel() / len(rows)

            hidden_gradient = gradient[:, None] * model.weights[2] * (hidden > 0)
            gradients = [inputs.T @ hidden_gradient, hidden_gradient.sum(axis=0), hidden.T @ gradient]
            step += 1
            for index, (parameter, derivative) in enumerate(zip(model.weights, gradients)):
                moments[index] = 0.9 * moments[index] + 0.1 * derivative
                velocities[index] = 0.999 * velocities[index] + 0.001 * derivative ** 2
                estimate = moments[index] / (1 - 0.9 ** step)
                variance = velocities[index] / (1 - 0.999 ** step)
                parameter -= 0.002 * (estimate / (np.sqrt(variance) + 1e-8) + 0.001 * parameter)
        if dev_score is None:
            continue
        score = dev_score(model)
        print(f"MLP epoch {epoch}: development nDCG@10 = {score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = [weight.copy() for weight in model.weights]
        if epoch - best_epoch >= patience:
            break
    if best_weights is not None:
        model.weights = best_weights
    return model, best_epoch or epochs
