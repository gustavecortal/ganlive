"""Winograd F(2x2, 3x3): the two passes of a 3x3 convolution that no family changes, and the
matrices. The products between them and the way back are each family's own."""

from __future__ import annotations

from ganlive.engine.codegen import Builder, linear, storage, wgsl

# Winograd F(2x2, 3x3) (Lavin and Gray, 2016): a 2x2 block of a 3x3 convolution from its 4x4
# input patch d and the kernel g is A^T [(G g G^T) * (B^T d B)] A, 16 products where the direct
# sum takes 36. The weights do not change between frames (the styles scale the input, the
# demodulation the output), so G g G^T is made once, at load.
B = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))      # B^T
G = ((1, 0, 0), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (0, 0, 1))
A = ((1, 1, 1, 0), (0, 1, -1, -1))                                    # A^T


def combine(rows, cols, value) -> str:
    """The WGSL sum of `rows[a] * value(i, j) * cols[b]` over i, j, its zero terms left out."""
    terms = []
    for i, ra in enumerate(rows):
        for j, cb in enumerate(cols):
            k = ra * cb
            if k:
                terms.append(("" if k == 1 else "-" if k == -1 else f"{k} * ") + value(i, j))
    return " + ".join(terms).replace("+ -", "- ")


def kernels(b: Builder, step: str, dst: str, weight: int, cin: int, cout: int) -> None:
    """Once, at load: the kernel of each (input, output pair), from `weight` in P, as its 16
    values, f16 pairs [16][cin][cout / 2]."""
    g = "\n".join(f"  let g{t} = unpack2x16float(P[(e + {t * cout}u) >> 1u]);" for t in range(9))
    stores = "\n".join(
        f"  Y[{p * cin * cout // 2}u + i] = pack2x16float("
        + combine(G[p // 4], G[p % 4], lambda y, x: f"g{y * 3 + x}") + ");"
        for p in range(16))
    n = cin * cout // 2
    groups, index = linear(n)
    b.step(step, wgsl(storage([("P", "array<u32>"), ("Y", "array<u32>"), ("U", "array<u32>")]) + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let ci = i / ${half}u; let co = 2u * (i % ${half}u);
  let e = U[0] + ci * ${taps}u + co;
${g}
${stores}
}""", index=index, n=n, half=cout // 2, taps=9 * cout, g=g, stores=stores),
           ["P", dst, b.params(f"{dst}.at", weight)], groups, load=True)


def patches(b: Builder, step: str, src: str, dst: str, cin: int, h: int, w: int) -> None:
    """Each frame: the 4x4 patch of every 2x2 block, B^T d B, as f16 pairs
    [16][cin / 2][blocks]."""
    bw, blocks = w // 2, h * w // 4
    plane, cells = cin // 2 * blocks, h * w
    reads = "\n".join(
        f"  let v{y}{x} = y0 + {y} >= 0 && y0 + {y} < {h} && x0 + {x} >= 0 && x0 + {x} < {w};\n"
        f"  let d{y}{x} = select(vec2f(0.0), unpack2x16float(X[base + select(0u, u32(y0 + {y}) * {w}u"
        f" + u32(x0 + {x}), v{y}{x})]), v{y}{x});"
        for y in range(4) for x in range(4))
    stores = "\n".join(
        f"  Y[{p * plane}u + i] = pack2x16float("
        + combine(B[p // 4], B[p % 4], lambda y, x: f"d{y}{x}") + ");"
        for p in range(16))
    groups, index = linear(plane)
    b.step(step, wgsl(storage([("X", "array<u32>"), ("Y", "array<u32>")]) + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let c2 = i / ${blocks}u; let blk = i % ${blocks}u;
  let y0 = 2 * i32(blk / ${bw}u) - 1; let x0 = 2 * i32(blk % ${bw}u) - 1;
  let base = c2 * ${cells}u;
${reads}
${stores}
}""", index=index, n=plane, blocks=blocks, bw=bw, cells=cells, reads=reads, stores=stores),
           [src, dst], groups)
