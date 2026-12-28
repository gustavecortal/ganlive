"""Matrix-vector products: the dense layers of every family that has some."""

from __future__ import annotations

import math

from ganlive.engine.codegen import Builder, linear, storage, wgsl

#: Threads that share one row of a matrix-vector product, and rows a workgroup takes.
ROW_THREADS, ROW_GROUP = 64, 4


def rows(b: Builder, name: str, parts: list[dict], src: str, dst: str, store: str,
         square: bool = False) -> None:
    """Matrix-vector products in one dispatch, `ROW_THREADS` threads summing each row: part L
    has `rows` rows of `k` weights at `w` in P, read against X from `x` (squared with
    `square`), its rows stored one after the other into Y. `store` writes row `r` (the
    part's row `i`) from its sum `s`, and may read B[L], the part's `b`."""
    starts = [0]
    for p in parts:
        starts.append(starts[-1] + p["rows"])
    total, n = starts[-1], len(parts)

    def table(values) -> str:
        return f"array<u32, {len(values)}>({', '.join(f'{v}u' for v in values)})"

    x = "X[X0[L] + k] * X[X0[L] + k]" if square else "X[X0[L] + k]"
    groups, index = linear(math.ceil(total / ROW_GROUP), 1)
    b.step(name, wgsl(storage([("P", "array<u32>"), ("X", "array<f32>"), ("Y", "array<f32>")]) + """
${HELPERS}
const START = ${starts};
const W = ${w}; const B = ${bias}; const K = ${k}; const X0 = ${x0};
var<workgroup> part: array<f32, ${size}>;
@compute @workgroup_size(${size})
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = ${index} * ${group}u + li / ${threads}u; let t = li % ${threads}u;
  var L = 0u;
  while (L + 1u < ${n}u && START[L + 1u] <= r) { L++; }
  let i = r - START[L];
  var s = 0.0;
  if (r < ${total}u) {
    for (var k = t; k < K[L]; k += ${threads}u) { s += w1(W[L] + i * K[L] + k) * ${x}; }
  }
  part[li] = s;
  workgroupBarrier();
  for (var half = ${half}u; half > 0u; half >>= 1u) {
    if (t < half) { part[li] += part[li + half]; }
    workgroupBarrier();
  }
  if (r < ${total}u && t == 0u) { s = part[li]; ${store} }
}""", starts=table(starts), w=table([p["w"] for p in parts]),
                      bias=table([p.get("b", 0) for p in parts]), k=table([p["k"] for p in parts]),
                      x0=table([p["x"] for p in parts]), size=ROW_THREADS * ROW_GROUP,
                      group=ROW_GROUP, threads=ROW_THREADS, half=ROW_THREADS // 2, n=n,
                      total=total, x=x, index=index, store=store),
           ["P", src, dst], groups)
