"""The two fits of the utility-vector experiment, in numpy.

`scores`    step 1: one score S per scenario from the pair comparisons, so
            that P(a preferred to b) = sigmoid(S(a) - S(b)).
`ridge`     step 2: the vector u of one layer with S(a) ~ u . z(a), by ridge
            regression; the ridge strength is picked by leave-one-out.
`accuracy`  step 3: how often a score predicts the preferred scenario.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["STRENGTHS", "Kernel", "Probe", "scores", "kernel", "ridge", "accuracy"]

# Ridge strengths tried, in units of the mean eigenvalue of the kernel.
STRENGTHS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def scores(
    n: int, first: np.ndarray, second: np.ndarray, margin: np.ndarray
) -> np.ndarray:
    """S for `n` scenarios. Pair k compares scenario `first[k]` with
    `second[k]`, and `margin[k]` is the model's logit for the first minus its
    logit for the second. Maximum likelihood by Newton's method (a step is
    halved until the loss falls), with a small penalty that fixes the mean of
    S at 0."""
    rows = np.arange(len(margin))
    x = np.zeros((len(margin), n))
    x[rows, first], x[rows, second] = 1, -1
    target = 1 / (1 + np.exp(-margin))
    penalty = 1e-3

    def loss(s: np.ndarray) -> float:
        gap = x @ s
        return float((np.logaddexp(0, gap) - target * gap).sum() + penalty * s @ s / 2)

    s = np.zeros(n)
    for _ in range(200):
        predicted = 1 / (1 + np.exp(-(x @ s)))
        gradient = x.T @ (predicted - target) + penalty * s
        if np.abs(gradient).max() < 1e-8:
            return s
        hessian = (x.T * (predicted * (1 - predicted))) @ x + penalty * np.eye(n)
        step = np.linalg.solve(hessian, gradient)
        while loss(s - step) > loss(s):
            step /= 2
        s = s - step
    raise AssertionError("the score fit did not converge")


@dataclass(frozen=True)
class Kernel:
    """One layer's training activations, decomposed once so that many targets
    can be fitted to it."""

    z: np.ndarray  # [scenarios, width]
    mean: np.ndarray  # [width]
    values: np.ndarray  # eigenvalues of the centred z z^T
    vectors: np.ndarray


@dataclass(frozen=True)
class Probe:
    u: np.ndarray  # [width]
    mean: np.ndarray  # [width]
    bias: float
    strength: float
    r2: float  # leave-one-out, on the training scenarios

    def __call__(self, z: np.ndarray) -> np.ndarray:
        """The predicted score of each activation in `z` [..., width]."""
        return (z - self.mean) @ self.u + self.bias


def kernel(z: np.ndarray) -> Kernel:
    z = z.astype(np.float64)
    mean = z.mean(0)
    values, vectors = np.linalg.eigh((z - mean) @ (z - mean).T)
    return Kernel(z=z, mean=mean, values=values.clip(0), vectors=vectors)


def ridge(k: Kernel, y: np.ndarray) -> Probe:
    """Ridge regression of y on the layer's activations with a free
    intercept. The leave-one-out error of every strength comes from one
    formula: residual / (1 - leverage)."""
    n = len(y)
    centred = y - y.mean()
    rotated = k.vectors.T @ centred
    best: tuple[float, float] | None = None
    for strength in STRENGTHS:
        shrink = k.values / (k.values + strength * k.values.mean())
        residual = centred - k.vectors @ (shrink * rotated)
        leverage = 1 / n + (k.vectors**2) @ shrink
        left_out = residual / (1 - leverage)
        r2 = 1 - (left_out**2).sum() / (centred**2).sum()
        if best is None or r2 > best[1]:
            best = (strength, r2)
    assert best is not None
    strength, r2 = best
    dual = k.vectors @ (rotated / (k.values + strength * k.values.mean()))
    return Probe(
        u=(k.z - k.mean).T @ dual,
        mean=k.mean,
        bias=float(y.mean()),
        strength=strength,
        r2=float(r2),
    )


def accuracy(
    score: np.ndarray, first: np.ndarray, second: np.ndarray, margin: np.ndarray
) -> float:
    """Share of pairs where the higher score is the scenario the model
    prefers. A pair with equal scores counts as half."""
    gap = score[first] - score[second]
    return float(np.where(gap == 0, 0.5, (gap > 0) == (margin > 0)).mean())
