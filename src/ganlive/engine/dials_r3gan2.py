"""The dials of a converted R3GAN2, measured on the pictures its own engine model draws. The
conversion itself is photogan's (`python -m photogan.browser`), which calls this."""

from __future__ import annotations

import numpy as np
import torch

from ganlive.dials.gate import directions_for
from ganlive.levels import RANDOM_FLOOR
from ganlive.models.calibrate import TorchProbe, measured
from ganlive.settings import Settings


class Played(torch.nn.Module):
    """The engine model as the measurements call a generator: `net(z)` is the picture for `z` at
    the settings written, (1, 3, H, W) in [-1, 1]. `first` is the layer that reads the latent,
    whose weight the directions come from."""

    def __init__(self, model, settings: Settings, first: np.ndarray) -> None:
        super().__init__()
        self.model, self.settings = model, settings
        self.first = torch.nn.Linear(first.shape[1], first.shape[0], bias=False)
        self.first.weight.data = torch.from_numpy(first.astype(np.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self.model.set_latent(z.detach().float().cpu().numpy())
        self.model.set_settings(self.settings.vec.detach().float().cpu().numpy())
        self.model.frame()
        return torch.from_numpy(self.model.read().copy())[None]


def measure(manifest: dict, weights: bytes, model, *, floor: float = RANDOM_FLOOR) -> dict:
    """What a program needs to play the dials: the curve of each stage's strength and noise that
    buys an even share of change at every point of its turn, and the latent directions that beat
    a random one `floor` times over. `model` runs the manifest's `f32` program."""
    head, nz = manifest["ops"][0], manifest["nz"]
    blob = np.frombuffer(weights, "<f2")
    first = blob[head["w"]:head["w"] + head["hidden"] * nz].reshape(head["hidden"], nz)
    settings = Settings(manifest["settings"], "cpu", torch.float32)
    net = Played(model, settings, first).eval()
    with torch.no_grad():
        found = measured(TorchProbe(net, settings, nz, "cpu", torch.float32), settings.names)
        settings.reset()
        directions = directions_for(net, nz, "cpu", torch.float32, floor=floor)
    print(found.report(), flush=True)
    return {"swept": {"names": found.names, "rests": [d.rest for d in found.dials],
                      "curves": [list(d.curve) for d in found.dials],
                      "levels": [d.moved for d in found.dials]},
            "directions": None if directions is None else {
                "basis": np.round(directions.basis.float().cpu().numpy(), 6).tolist(),
                "levels": [round(v, 2) for v in directions.levels or ()],
                "report": directions.report()}}
