"""Base numerical distributions for synthetic KV tensors.

Every sampler: f(shape, gen, device) -> float32 tensor, roughly unit scale.
Scale / outliers / layer-head dependence are applied separately (see generator.py).
`gen` is a CPU torch.Generator; data is created on CPU and moved to `device`
so results are bit-identical across devices.
"""
from __future__ import annotations

import torch


def normal(shape, gen):
    return torch.randn(shape, generator=gen)


def uniform(shape, gen):
    # non-gaussian bounded, unit variance
    return (torch.rand(shape, generator=gen) - 0.5) * 12 ** 0.5


def laplace(shape, gen):
    u = torch.rand(shape, generator=gen).clamp_(1e-7, 1 - 1e-7) - 0.5
    return -torch.sign(u) * torch.log1p(-2 * u.abs()) / 2 ** 0.5


def student_t(shape, gen, df: float = 3.0):
    """Heavy-tailed; unit variance for df>2."""
    z = torch.randn(shape, generator=gen)
    x = z / torch.sqrt(_chi2(shape, df, gen) / df)
    return x / (df / (df - 2)) ** 0.5 if df > 2 else x


def _chi2(shape, df, gen):
    # sum of squared normals (integer df) -- generator-controlled and deterministic
    k = max(1, int(round(df)))
    acc = torch.zeros(shape)
    for _ in range(k):
        acc += torch.randn(shape, generator=gen) ** 2
    return acc


def sparse(shape, gen, density: float = 0.1):
    mask = torch.rand(shape, generator=gen) < density
    return torch.randn(shape, generator=gen) * mask / density ** 0.5


def bimodal(shape, gen):
    sign = (torch.rand(shape, generator=gen) < 0.5).float() * 2 - 1
    return sign * 1.0 + 0.3 * torch.randn(shape, generator=gen)


def correlated(shape, gen, rank: int = 8, noise: float = 0.2):
    """Low-rank structure across the channel dim plus AR(1) smoothness over tokens.
    shape = (..., T, D)."""
    *lead, T, D = shape
    basis = torch.randn(*lead, rank, D, generator=gen) / rank ** 0.5
    coef = torch.randn(*lead, T, rank, generator=gen)
    # AR(1) smoothing over tokens (cheap via cumulative exponential filter in chunks)
    coef = _ar1(coef, 0.9)
    x = coef @ basis + noise * torch.randn(shape, generator=gen)
    return x / x.std().clamp_min(1e-6)


def _ar1(x, a, taps: int = 64):
    """Approximate AR(1) smoothing along the token dim (-2) with a truncated
    causal exponential kernel (vectorised; unit variance preserved)."""
    k = a ** torch.arange(taps, dtype=x.dtype)
    k = k / k.pow(2).sum().sqrt()
    *lead, T, R = x.shape
    y = x.reshape(-1, T, R).transpose(1, 2).reshape(-1, 1, T)       # (B*R, 1, T)
    y = torch.nn.functional.pad(y, (taps - 1, 0))
    y = torch.nn.functional.conv1d(y, k.flip(0).view(1, 1, -1))
    return y.reshape(-1, R, T).transpose(1, 2).reshape(*lead, T, R)


DISTRIBUTIONS = {
    "normal": normal,
    "uniform": uniform,
    "laplace": laplace,
    "student_t": student_t,
    "sparse": sparse,
    "bimodal": bimodal,
    "correlated": correlated,
}
