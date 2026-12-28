"""The dials of a converted R3GAN2, measured on the pictures its own engine model draws. The
conversion itself is photogan's (`python -m photogan.browser`), which calls this."""

from __future__ import annotations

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
#: Full travel moves the picture this share of the way to an unrelated one.
TRAVEL = 0.5


class Played(torch.nn.Module):
    """The engine model as the measurements call a generator: `net(z)` is the picture for `z` at
    the settings written, (1, 3, H, W) in [-1, 1]."""

    def __init__(self, model, settings: Settings) -> None:
        super().__init__()
        self.model, self.settings = model, settings

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self.model.set_latent(z.detach().float().cpu().numpy())
        self.model.set_settings(self.settings.vec.detach().float().cpu().numpy())
        self.model.frame()
        return torch.from_numpy(self.model.read().copy())[None]


def directions_of(net: Played, nz: int, seeds: int = 6) -> tuple[torch.Tensor, list[float], str]:
    """The latent directions the whole generator is most sensitive to (`derive.metric`), that beat
    random ones: rows scaled so that a dial's full travel buys the same change on each, what it
    buys in 8-bit levels, and a report."""
    dtype = torch.float32
    basis, strength = derive._top(derive.metric(net, nz, "cpu", dtype, seeds=seeds).float(),
                                  2 * table.DIRECTIONS)
    found = derive.Directions(basis=basis, strength=strength, source="image metric", shape=(nz, nz))
    random = derive.verify(net, derive.random_like(found, count=16), "cpu", dtype, amount=JUDGED_AT)
    bar = sum(random) / len(random)
    up, down = derive.travel(net, found, "cpu", dtype, JUDGED_AT)
    found, up, down = derive.orient(found, up, down)
    moved = derive.middle(up, down)
    keep = sorted((i for i, level in enumerate(moved) if level >= FLOOR * bar),
                  key=lambda i: -moved[i])[:table.DIRECTIONS]
    pictures = [net(latent(nz, 100 + k, "cpu", dtype)) for k in range(8)]
    apart = [levels(a, b) for i, a in enumerate(pictures) for b in pictures[:i]]
    target = TRAVEL * sum(apart) / len(apart)

    def bought(row: torch.Tensor, scale: float) -> float:
        one = derive.Directions(basis=row[None] * scale, strength=strength[:1], source="", shape=(nz, nz))
        return derive.middle(*derive.travel(net, one, "cpu", dtype, table.DIRECTION_RANGE))[0]

    rows, reached = [], []
    for i in keep:
        lo, hi = 0.0, 2.0
        for _ in range(6):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if bought(found.basis[i], mid) < target else (lo, mid)
        rows.append(found.basis[i] * (lo + hi) / 2)
        reached.append(bought(rows[-1], 1.0))
    report = (f"{len(keep)} of {len(moved)} directions of the whole generator beat a random one "
              f"{FLOOR:g}x at a push of {JUDGED_AT:g}: "
              + ", ".join(f"{moved[i] / bar:.1f}x" for i in keep))
    return torch.stack(rows) if rows else torch.zeros(0, nz), reached, report


def measure(manifest: dict, model) -> dict:
    """What a program needs to play the dials: the curve of each stage's strength and noise that
    buys an even share of change at every point of its turn, and the latent directions. `model`
    runs the manifest's `f32` program."""
    nz, settings = manifest["nz"], Settings(manifest["settings"], "cpu", torch.float32)
    net = Played(model, settings).eval()
    with torch.no_grad():
        found = measured(TorchProbe(net, settings, nz, "cpu", torch.float32), settings.names)
        settings.reset()
        rows, reached, report = directions_of(net, nz)
    print(f"{found.report()}\n{report}", flush=True)
    return {"swept": {"names": found.names, "rests": [d.rest for d in found.dials],
                      "curves": [list(d.curve) for d in found.dials],
                      "levels": [d.moved for d in found.dials]},
            "directions": None if not len(rows) else {
                "basis": np.round(rows.numpy(), 6).tolist(),
                "levels": [round(v, 2) for v in reached], "report": report}}
