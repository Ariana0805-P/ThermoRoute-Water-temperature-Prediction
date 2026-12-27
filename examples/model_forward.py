"""Run the unchanged core model on synthetic inputs; no study data or weights."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from thermoroute import config as C
from thermoroute.thermoroute import ThermoRoute


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    batch_size, history, n_vars, n_stations = 4, 32, 7, 2
    horizons = (1, 3, 7)
    today = torch.tensor([14.0, 16.0, 12.0, 18.0])
    clim_today = torch.full((batch_size,), 13.0)
    clim_target = torch.full((batch_size, len(horizons)), 13.0)
    decay = torch.tensor(0.9) ** torch.tensor(horizons)
    anchor = clim_target + (today - clim_today)[:, None] * decay[None, :]
    batch = {
        "X": torch.randn(batch_size, history, n_vars),
        "Mask": torch.ones(batch_size, history, n_vars, dtype=torch.bool),
        "station": torch.tensor([0, 1, 0, 1]),
        "phys_std": torch.randn(batch_size, 4),
        "wtemp_t": today,
        "clim_t": clim_today,
        "clim_tgt": clim_target,
        "damped_prior": anchor,
        "logflowz": torch.randn(batch_size),
        "wlevelz": torch.zeros(batch_size),
        "season": torch.tensor([[0.0, 1.0]]).repeat(batch_size, 1),
        "gate": torch.randn(batch_size, 6),
    }
    # Exercise the missing-data token path as well as the observed-input path.
    batch["Mask"][0, -1, 0] = False
    model = ThermoRoute(
        n_vars=n_vars,
        n_stations=n_stations,
        horizons=horizons,
        cfg=C.TRAIN,
        n_phys=4,
        delta_scale=C.DELTA_SCALE,
    ).eval()
    with torch.inference_mode():
        out = model(batch)
    assert out.point.shape == (batch_size, len(horizons))
    assert torch.isfinite(out.point).all()
    assert (torch.abs(out.point - anchor) <= C.DELTA_SCALE + 1e-6).all()
    assert (out.q05 <= out.q50).all() and (out.q50 <= out.q95).all()
    assert torch.allclose(out.pi.sum(-1), torch.ones(batch_size), atol=1e-6)
    allocation = out.lag_weights.sum(dim=(-1, -2))
    assert torch.allclose(allocation, torch.ones_like(allocation), atol=1e-5)
    print("Synthetic forward pass passed for leads", horizons)
    print("Point forecast shape:", tuple(out.point.shape))
    print("Trainable parameters:", model.n_params())
    print("These untrained predictions are only an interface demonstration.")


if __name__ == "__main__":
    main()
