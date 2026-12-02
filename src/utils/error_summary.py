import torch

TRIM = 0.05  # share of worst predictions left out in the "trimmed" errors
QUANTILES = [0.5, 0.9, 0.95, 0.99]


def summarise(abs_err):
    """Errors of one model on one split, from its absolute errors in degC:
    MSE (degC²), RMSE, MAE (degC) on all samples and without the 5% largest absolute
    errors (individual predictions), plus absolute-error quantiles."""
    abs_err = abs_err.double()
    kept = torch.sort(abs_err).values[: int(round((1 - TRIM) * len(abs_err)))]
    mse, mse_t = (abs_err**2).mean().item(), (kept**2).mean().item()
    return {
        "mse": mse, "rmse": mse**0.5, "mae": abs_err.mean().item(),
        "trimmed": {"mse": mse_t, "rmse": mse_t**0.5, "mae": kept.mean().item(), "share_removed": TRIM},
        "abs_err_quantiles": {str(q): v.item() for q, v in zip(QUANTILES, torch.quantile(abs_err, torch.tensor(QUANTILES, dtype=torch.double)))},
    }
