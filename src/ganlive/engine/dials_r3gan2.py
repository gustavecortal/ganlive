"""The dials of a converted R3GAN2, measured on the pictures its own engine model draws. The
conversion itself is photogan's (`python -m photogan.browser`), which calls this."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from ganlive.dials import derive, table
from ganlive.models.calibrate import TorchProbe, measured
from ganlive.models.common import latent
from ganlive.pixels import levels
from ganlive.settings import Settings

#: The push directions are judged at. At a dial's full range a random direction already moves
#: this family's picture over half as far as an unrelated picture is, so none can stand out.
JUDGED_AT = 0.5
#: How many times a random direction's effect a direction must have there.
FLOOR = 1.5
#: Random directions that effect is averaged over: a low bar needs a steadier one than most.
PROBES = 16
#: Full travel moves the picture this share of the way to an unrelated one.
TRAVEL = 0.5


class Played(torch.nn.Module):
    """The engine model as the measurements call a generator: `net(z)` is the picture for `z` at
    the settings written, (1, 3, H, W) in [-1, 1]."""

    def __init__(self, model, settings: Settings) -> None:
        super().__init__()
        self.model, self.settings = model, settings

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self.model.set_latent(z.numpy())
        self.model.set_settings(self.settings.vec.numpy())
        self.model.frame()
        return torch.from_numpy(self.model.read().copy())[None]


def directions_of(net: Played, nz: int) -> tuple[derive.Directions, list[float]]:
    """The latent directions the whole generator is most sensitive to (`derive.metric`) that beat
    random ones, scaled so that a dial's full travel buys the same change on each, and what it
    buys in 8-bit levels."""
    dtype = torch.float32
    basis, strength = derive._top(derive.metric(net, nz, "cpu", dtype, seeds=6).float(),
                                  2 * table.DIRECTIONS)
    found = derive.Directions(basis=basis, strength=strength, source="image metric", shape=(nz, nz))
    found = derive.rank(net, found, "cpu", dtype, JUDGED_AT, floor=0.0, relative=FLOOR,
                        keep_best=table.DIRECTIONS, probes=PROBES)
    pictures = [net(latent(nz, 100 + k, "cpu", dtype)) for k in range(8)]
    apart = [levels(a, b) for i, a in enumerate(pictures) for b in pictures[:i]]
    target = TRAVEL * sum(apart) / len(apart)

    def scaled(by: torch.Tensor) -> tuple[derive.Directions, list[float]]:
        rows = replace(found, basis=found.basis * by[:, None])
        return rows, derive.middle(*derive.travel(net, rows, "cpu", dtype, table.DIRECTION_RANGE))

    low, high = torch.zeros(len(found)), torch.full((len(found),), 2.0)
    for _ in range(6):
        middle = (low + high) / 2
        short = torch.tensor(scaled(middle)[1]) < target
        low, high = torch.where(short, middle, low), torch.where(short, high, middle)
    return scaled((low + high) / 2)


def measure(manifest: dict, model) -> dict:
    """What a program needs to play the dials: the curve of each stage's strength and noise that
    buys an even share of change at every point of its turn, and the latent directions. `model`
    runs the manifest's `f32` program."""
    nz, settings = manifest["nz"], Settings(manifest["settings"], "cpu", torch.float32)
    net = Played(model, settings).eval()
    with torch.no_grad():
        found = measured(TorchProbe(net, settings, nz, "cpu", torch.float32), settings.names)
        settings.reset()
        directions, reached = directions_of(net, nz)
    report = directions.report()
    print(f"{found.report()}\n{report}", flush=True)
    return {"swept": found.swept(),
            "directions": None if not len(directions) else {
                "basis": np.round(directions.basis.numpy(), 6).tolist(),
                "levels": [round(v, 2) for v in reached], "report": report}}
