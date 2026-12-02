"""Paired calendar-block intervals for fixed classifiers evaluated on company holdouts."""

import numpy as np


def calendar_weights(rng, draws, strata, block_days):
    """Count selected dates per draw, wrapping and truncating blocks within each stratum."""
    weights = np.zeros((draws, sum(strata)), dtype=np.int64)
    offset = 0
    for days in strata:
        starts = rng.integers(days, size=(draws, (days + block_days - 1) // block_days))
        indices = (starts[:, :, None] + np.arange(block_days)) % days
        indices = indices.reshape(draws, -1)[:, :days]
        flat = indices + np.arange(draws)[:, None] * days
        weights[:, offset:offset + days] = np.bincount(flat.ravel(), minlength=draws * days).reshape(draws, days)
        offset += days
    return weights


def macro_f1(matrices):
    denom = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    return (2 * matrices.diagonal(axis1=-2, axis2=-1) / denom.clip(min=1)).mean(axis=-1)


def paired_metrics(matrices, mortgage):
    """Axes are arm, optional draw, company, true class and predicted class."""
    pooled = matrices.sum(axis=-3)
    by_company = macro_f1(matrices)
    recall_denominator = matrices[..., mortgage, :].sum(axis=-1)
    if np.any(recall_denominator == 0):
        raise ValueError("Mortgage recall is undefined in a company or resampled window")
    accuracy = pooled.diagonal(axis1=-2, axis2=-1).sum(axis=-1) / pooled.sum(axis=(-2, -1))
    return np.concatenate([macro_f1(pooled)[..., None], by_company.min(axis=-1)[..., None], accuracy[..., None],
                           by_company, matrices[..., mortgage, mortgage] / recall_denominator], axis=-1)


def paired_block_intervals(matrices, strata, *, block_days=7, draws=10000, seed=42, mortgage=2):
    """Input axes are arm, consecutive day, company, true class and predicted class."""
    matrices = np.asarray(matrices)
    if (matrices.ndim != 5 or matrices.shape[0] != 2 or matrices.shape[-2] != matrices.shape[-1]
            or not 0 <= mortgage < matrices.shape[-1] or not np.issubdtype(matrices.dtype, np.integer)
            or (matrices < 0).any() or not np.array_equal(matrices[0].sum(-1), matrices[1].sum(-1))):
        raise ValueError("Expected two integer confusion arrays with identical daily company and label counts")
    if (not strata or any(n < 1 for n in strata) or sum(strata) != matrices.shape[1]
            or not 1 <= block_days <= min(strata) or draws < 2):
        raise ValueError("Invalid calendar strata, block length or number of draws")
    sites = matrices.shape[2]
    names = ["pooled_macro_f1", "worst_company_macro_f1", "pooled_accuracy",
             *(f"company_{s}_macro_f1" for s in range(sites)), *(f"company_{s}_mortgage_recall" for s in range(sites))]
    points = paired_metrics(matrices.sum(axis=1), mortgage)
    rng = np.random.default_rng(seed)
    sampled = []
    for start in range(0, draws, 128):
        weights = calendar_weights(rng, min(128, draws - start), strata, block_days)
        totals = np.einsum("bd,adstp->abstp", weights, matrices, optimize=True)
        sampled.append(paired_metrics(totals, mortgage))
    samples = np.concatenate(sampled, axis=1)
    differences = 100 * (samples[0] - samples[1])
    bounds = np.quantile(differences, [.025, .975], axis=0)
    arm_bounds = np.quantile(samples, [.025, .975], axis=1)
    return {name: {"scores": points[:, i].tolist(), "score_ci95": arm_bounds[:, :, i].T.tolist(),
                   "difference_points": float(100 * (points[0, i] - points[1, i])),
                   "difference_ci95_points": bounds[:, i].tolist()} for i, name in enumerate(names)}
