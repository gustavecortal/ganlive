"""Compile an R3GAN2 latent generator and its small decoder into one program, from the latent
to the pixels, so that no picture crosses to the host.

The manifest is written by photogan (`python -m photogan.browser`), its weights normalised and
its gains folded in. Ops, activations being fp16 channel pairs packed in u32:
  head     z -> dense -> leaky ReLU -> grouped learned basis, the 4x6 base map
  point    1x1 convolution as a matrix product, then one of the endings below
  grouped  3x3 convolution in groups of 32 channels
  conv     3x3 convolution
  up       x2 by moving channels to space, then the [1, 2, 1] blur in both directions
  summary  each channel's mean and deviation over the map, through two dense layers, to the gains
           and shifts of another op's output
An ending is a bias, those gains and shifts, noise, a residual addition to `out` in place, and an activation. `conv`
can also move its channels to space ("shuffle") or draw 4x4 pixels a cell ("pixels").
"""

from __future__ import annotations

import math

from ganlive.engine import direct
from ganlive.engine.codegen import FORMAT, Builder, bindings, linear, storage, wgsl
from ganlive.engine.direct import conv3x3
from ganlive.engine.gemm import depth, matmul, split
from ganlive.engine.noise import NOISE, noise_seed
from ganlive.engine.program_stylegan2 import WINO_A, WINO_B, WINO_G, _combine


def compile_r3gan2(manifest: dict, plans: dict | None = None, output: str = "rgba8",
                   browser: bool = False) -> dict:
    """The program for `manifest`, with the outputs of `program.compile_program`."""
    b = Builder(manifest, plans or {}, browser=browser)
    m = manifest
    b.buffer("P", m["bytes"], init="weights")
    b.buffer("Z", m["nz"] * 4)
    b.buffer("K", len(m["settings"]) * 4, init="ones")
    b.buffer("out", m["height"] * m["width"] * (12 if output == "f32" else 4))
    for name, (c, h, w) in m["tensors"].items():
        b.buffer(name, c // 2 * h * w * 4)
    makers = {"head": _head, "point": _point, "grouped": _conv, "conv": _conv, "up": _up,
              "summary": _summary}
    for op in m["ops"]:
        makers[op["op"]](b, op, output)
    return {"format": FORMAT, "nz": m["nz"], "height": m["height"], "width": m["width"],
            "settings": m["settings"], "output": output, "shaders": b.shaders,
            "buffers": b.buffers, "load": b.load, "steps": b.steps}


def plan_choices(manifest: dict) -> dict[str, list[dict]]:
    """Each layer's plans worth trying, by the name of its step."""
    points = [{"rm": rm, "rn": rn} for rm in (4, 8) for rn in (1, 2)]
    wino = [{"wino": True, "rm": rm, **({"S": S} if S else {})} for rm in (4, 8) for S in (None, 1, 2, 4)]
    return {op["name"]: points if op["op"] == "point" else
            direct.CHOICES + (wino if wino_fits(op, manifest["tensors"]) else [])
            for op in manifest["ops"] if op["op"] in ("point", "grouped", "conv")}


def _ending(b: Builder, op: dict, output: str) -> tuple[list, str]:
    """The bindings an op's ending needs and its WGSL, given the sum `s` of channels c..c+3 at
    pixel `px` of an h x w map."""
    entries, lines = [], []
    if "bias" in op:
        lines.append(f"s += w4({op['bias']}u + c);")
    if "summary" in op:
        half = b.shape(op["out"])[0] // 4
        entries.append(("G", "array<vec4f>", op["summary"]))
        lines.append(f"s = s * (1.0 + G[c / 4u]) + G[c / 4u + {half}u];")
    if "noise" in op:
        _, h, w = b.shape(op["out"])
        key = f"noise.{op['name']}"
        b.buffer(key, h * w * 4)
        b.buffer(f"{key}.n", 8, init="words", words=[h * w, noise_seed(op["name"])])
        b.step(key, NOISE, [key, f"{key}.n"], linear(h * w, 256)[0], load=True)
        entries += [("N", "array<f32>", key), ("K", "array<f32>", "K")]
        lines.append(f"s += w4({op['noise']}u + c) * N[px] * K[{op['slot']}u];")
    if op.get("pixels"):
        return entries, "\n".join(lines) + _pixels(b, op, output)
    c, h, w = b.shape(op["out"])
    if op.get("shuffle"):
        # c counts 4 channels in each of 4 places. In bits, because Windows' software adapter
        # got the same indices wrong when written as divisions and remainders.
        lines.append(f"let to = (c >> 4u) << 1u; let at = (px / {w // 2}u * 2u + ((c >> 3u) & 1u)) * {w}u "
                     f"+ px % {w // 2}u * 2u + ((c >> 2u) & 1u);")
    else:
        lines.append("let to = c / 2u; let at = px;")
    lines.append(f"let i = to * {h * w}u + at; let j = i + {h * w}u;")
    if op.get("add"):
        if "slot" in op:                # how strongly the stage this layer closes acts
            entries.append(("K", "array<f32>", "K"))
            lines.append(f"s *= K[{op['slot']}u];")
        lines.append("s += vec4f(unpack2x16float(Y[i]), unpack2x16float(Y[j]));")
    if "slope" in op:
        lines.append("s = max(s, vec4f(0.0));" if op["slope"] == 0 else f"s = select(s * {op['slope']}, s, s > vec4f(0.0));")
    lines.append("Y[i] = pack2x16float(s.xy); Y[j] = pack2x16float(s.zw);")
    return entries, "\n".join(lines)


def _pixels(b: Builder, op: dict, output: str) -> str:
    """Channels 4k .. 4k + 3 are red, green, blue and nothing, of the k-th pixel of a cell."""
    w, plane = b.m["width"], b.m["width"] * b.m["height"]
    at = f"\nlet at = (px / {w // 4}u * 4u + (c >> 4u)) * {w}u + px % {w // 4}u * 4u + ((c >> 2u) & 3u);\n"
    if output == "f32":
        return at + f"s = clamp(s, vec4f(-1.0), vec4f(1.0)); Y[at] = s.x; Y[{plane}u + at] = s.y; Y[{2 * plane}u + at] = s.z;"
    rgb = "s.zyx" if output == "bgra8" else "s.xyz"
    return at + f"Y[at] = pack4x8unorm(vec4f({rgb} * 0.5 + 0.5, 1.0));"


def _target(op: dict, output: str) -> tuple[str, str, str]:
    if op.get("pixels"):
        return ("Y", "array<f32>" if output == "f32" else "array<u32>", "out")
    return ("Y", "array<u32>", op["out"])


def _point(b: Builder, op: dict, output: str) -> None:
    cin, h, w = b.shape(op["in"])
    cout, M = b.shape(op["out"])[0], h * w
    plan = {"rm": 4, "rn": 1, **b.overrides.get(op["name"], {})}
    extra, ending = _ending(b, op, output)
    decl, bufs = bindings([("P", "array<u32>", "P"), ("X", "array<u32>", op["in"]),
                           _target(op, output), *extra])
    gather = "\n".join(f"      if (m4 + {i}u < {M}u) {{ let x = unpack2x16float(X[k / 2u * {M}u + m4 + {i}u]); "
                       f"v0[{i}] = x.x; v1[{i}] = x.y; }}" for i in range(4))
    code, groups = matmul(
        M=M, N=cout, K=cin, S=1, rm=plan["rm"], rn=plan["rn"], mats=("v",),
        tk=depth(b.shared, plan["rm"], plan["rn"], 1), decl=decl + wgsl("${HELPERS}"), gather=gather,
        bload=f"      Bv[e] = w4({op['w']}u + k * {cout}u + nn);",
        finish=lambda acc: f"    let px = m; var s = {acc['v']};\n{ending}")
    b.step(op["name"], code, bufs, groups)


def _conv(b: Builder, op: dict, output: str) -> None:
    cin, h, w = b.shape(op["in"])
    cout = op["channels"]
    default = {"by": 2, "bx": 2, "oct": 8, **({"slm": True} if b.browser else {})}
    if b.overrides.get(op["name"], {}).get("wino"):
        _wino(b, op, output)
        return
    plan = direct.check(dict(b.overrides.get(op["name"], default)), op["name"], cout, h, w)
    extra, ending = _ending(b, op, output)
    # An automatic layout drops a binding the shader never reads.
    weights = [("P", "array<u32>", "P")] if "w4(" in ending or not plan.get("f32") else []
    conv3x3(b, step=op["name"], cin=cin, cout=cout, h=h, w=w, plan=plan, mats={"v": op["w"]},
            entries=[*weights, ("X", "array<u32>", op["in"]), _target(op, output), *extra],
            finish=lambda acc: f"    var s = {acc['v']};\n{ending}", groups=op.get("groups", 1))


def wino_fits(op: dict, tensors: dict) -> bool:
    """Whether a conv can run through Winograd: 2x2 blocks and whole product tiles."""
    cin, h, w = tensors[op["in"]]
    return (op["op"] == "conv" and h % 2 == 0 and w % 2 == 0 and cin % 16 == 0
            and op["channels"] % 32 == 0)


def _wino(b: Builder, op: dict, output: str) -> None:
    """A conv through Winograd F(2x2, 3x3), as `program_stylegan2._wino` without its styles: each
    2x2 block from the 4x4 patch around it, in 16 products where the direct sum takes 36."""
    cin, h, w = b.shape(op["in"])
    cout, name = op["channels"], op["name"]
    if not wino_fits(op, b.m["tensors"]):
        raise ValueError(f"{name}: {cin} to {cout} channels at {h}x{w} does not fit Winograd")
    bw, blocks, half = w // 2, h * w // 4, cout // 2
    kernels = b.buffer(f"{name}.kernels", 16 * cin * cout * 2)
    values = "\n".join(f"  let g{t} = unpack2x16float(P[(e + {t * cout}u) >> 1u]);" for t in range(9))
    stores = "\n".join(
        f"  Y[{p * cin * half}u + i] = pack2x16float("
        + _combine(WINO_G[p // 4], WINO_G[p % 4], lambda y, x: f"g{y * 3 + x}") + ");" for p in range(16))
    groups, index = linear(cin * half)
    b.step(kernels, wgsl(storage([("P", "array<u32>"), ("Y", "array<u32>")]) + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let e = ${weight}u + (i / ${half}u) * ${taps}u + 2u * (i % ${half}u);
${values}
${stores}
}""", index=index, n=cin * half, half=half, weight=op["w"], taps=9 * cout, values=values, stores=stores),
           ["P", kernels], groups, load=True)

    # The 4x4 patch of every block, transformed: fp16 pairs [16][cin / 2][blocks].
    plane = cin // 2 * blocks
    patches = _shared(b, "patches", 16 * plane * 4)
    reads = "\n".join(
        f"  let v{y}{x} = y0 + {y} >= 0 && y0 + {y} < {h} && x0 + {x} >= 0 && x0 + {x} < {w};\n"
        f"  let d{y}{x} = select(vec2f(0.0), unpack2x16float(X[base + select(0u, u32(y0 + {y}) * {w}u"
        f" + u32(x0 + {x}), v{y}{x})]), v{y}{x});" for y in range(4) for x in range(4))
    stores = "\n".join(
        f"  Y[{p * plane}u + i] = pack2x16float("
        + _combine(WINO_B[p // 4], WINO_B[p % 4], lambda y, x: f"d{y}{x}") + ");" for p in range(16))
    groups, index = linear(plane)
    b.step(f"{name}.patches", wgsl(storage([("X", "array<u32>"), ("Y", "array<u32>")]) + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let c2 = i / ${blocks}u; let block = i % ${blocks}u;
  let y0 = 2 * i32(block / ${bw}u) - 1; let x0 = 2 * i32(block % ${bw}u) - 1;
  let base = c2 * ${cells}u;
${reads}
${stores}
}""", index=index, n=plane, blocks=blocks, bw=bw, cells=h * w, reads=reads, stores=stores),
           [op["in"], patches], groups)

    # The 16 products, `par` being which.
    plan = b.overrides[name]
    rm, rn = plan.get("rm", 4), plan.get("rn", 1)
    tk = depth(b.shared, rm, rn, 1)
    S = plan.get("S") or split(math.ceil(blocks / (8 * rm)) * (cout // (32 * rn)) * 16, cin // tk)
    sums = _shared(b, "sums", 16 * S * blocks * cout * 4)
    gather = (f"      let base = (par * {cin // 2}u + k / 2u) * {blocks}u;\n" + "\n".join(
        f"      if (m4 + {i}u < {blocks}u) {{ let x = unpack2x16float(X[base + m4 + {i}u]); "
        f"v0[{i}] = x.x; v1[{i}] = x.y; }}" for i in range(4)))
    decl, bufs = bindings([("X", "array<u32>", patches), ("Y", "array<vec4f>", sums),
                           ("V", "array<u32>", kernels)])
    code, groups = matmul(
        M=blocks, N=cout, K=cin, S=S, rm=rm, rn=rn, mats=("w",), decl=decl, gather=gather, parts=16, tk=tk,
        bload=f"      let q = ((par * {cin}u + k) * {cout}u + nn) / 2u; "
              f"Bw[e] = vec4f(unpack2x16float(V[q]), unpack2x16float(V[q + 1u]));")
    b.step(f"{name}.products", code, bufs, groups)

    # Back: the four pixels of each block from its 16 sums.
    extra, ending = _ending(b, op, output)
    total = "\n".join(
        f"  var m{p} = " + " + ".join(f"X[({(p * S + s) * blocks}u + block) * {cout // 4}u + c / 4u]"
                                     for s in range(S)) + ";" for p in range(16))
    pixels = "\n".join(
        f"  {{ let px = (2u * (block / {bw}u) + {i}u) * {w}u + 2u * (block % {bw}u) + {j}u;\n    var s = "
        + _combine(WINO_A[i], WINO_A[j], lambda a, c: f"m{a * 4 + c}") + f";\n{ending} }}"
        for i in range(2) for j in range(2))
    weights = [("P", "array<u32>", "P")] if "w4(" in ending else []
    decl, bufs = bindings([*weights, ("X", "array<vec4f>", sums), _target(op, output), *extra])
    n = blocks * cout // 4
    groups, index = linear(n)
    b.step(name, wgsl(decl + ("${HELPERS}" if weights else "") + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let c = (i % ${q4}u) * 4u; let block = i / ${q4}u;
${total}
${pixels}
}""", index=index, n=n, q4=cout // 4, total=total, pixels=pixels), bufs, groups)


def _shared(b: Builder, name: str, size: int) -> str:
    """A buffer every layer that needs one of its name uses in turn, as large as the largest."""
    return b.buffer(name, max(size, b.buffers.get(name, {}).get("size", 0)))


def _head(b: Builder, op: dict, output: str) -> None:
    """hidden = lrelu(W z + bias), then each of its groups times the group's basis of maps."""
    hidden, group = op["hidden"], op["group"]
    _, h, w = b.shape(op["out"])
    cells, nz = h * w, b.m["nz"]
    b.buffer("hidden", hidden * 4)
    b.step("dense", wgsl(storage([("P", "array<u32>"), ("Z", "array<vec4f>"), ("Y", "array<f32>")]) + """
${HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${hidden}u) { return; }
  var s = 0.0;
  for (var i = 0u; i < ${nz4}u; i++) { s += dot(w4(${w}u + id.x * ${nz}u + 4u * i), Z[i]); }
  s += w1(${bias}u + id.x);
  Y[id.x] = select(s * ${slope}, s, s > 0.0);
}""", hidden=hidden, nz4=nz // 4, nz=nz, w=op["w"], bias=op["bias"], slope=op["slope"]),
           ["P", "Z", "hidden"], [math.ceil(hidden / 64), 1, 1])
    n = hidden // 2 * cells
    groups, index = linear(n)
    b.step("basis", wgsl(storage([("P", "array<u32>"), ("X", "array<f32>"), ("Y", "array<u32>")]) + """
${HELPERS}
fn at(o: u32, cell: u32) -> f32 {
  var s = 0.0; let g = o / ${group}u;
  for (var c = 0u; c < ${group}u; c += 4u) {
    let x = g * ${group}u + c;
    s += dot(vec4f(X[x], X[x + 1u], X[x + 2u], X[x + 3u]), w4(${basis}u + (o * ${cells}u + cell) * ${group}u + c));
  }
  return select(s * ${slope}, s, s > 0.0);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = ${index};
  if (i >= ${n}u) { return; }
  let pair = i / ${cells}u; let cell = i % ${cells}u;
  Y[i] = pack2x16float(vec2f(at(2u * pair, cell), at(2u * pair + 1u, cell)));
}""", group=group, basis=op["basis"], cells=cells, slope=op["slope"], n=n, index=index),
           ["P", "hidden", op["out"]], groups)


def _summary(b: Builder, op: dict, output: str) -> None:
    c, h, w = b.shape(op["in"])
    hidden, channels, name = op["hidden"], op["channels"], op["name"]
    b.buffer(f"{name}.moments", 8 * c)
    b.buffer(f"{name}.hidden", 4 * hidden)
    b.buffer(name, 4 * channels)
    # One workgroup a channel pair, its 64 threads sharing the map.
    b.step(f"{name}.moments", wgsl(storage([("X", "array<u32>"), ("Y", "array<f32>")]) + """
var<workgroup> F: array<vec4f, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  var s = vec4f(0.0);
  for (var i = li; i < ${n}u; i += 64u) { let v = unpack2x16float(X[wg.x * ${n}u + i]); s += vec4f(v, v * v); }
  F[li] = s;
  workgroupBarrier();
  if (li > 0u) { return; }
  var t = vec4f(0.0);
  for (var i = 0u; i < 64u; i++) { t += F[i]; }
  t /= ${n}.0;
  let d = sqrt(max(t.zw - t.xy * t.xy, vec2f(0.0)));
  Y[2u * wg.x] = t.x; Y[2u * wg.x + 1u] = t.y; Y[${c}u + 2u * wg.x] = d.x; Y[${c}u + 2u * wg.x + 1u] = d.y;
}""", n=h * w, c=c), [op["in"], f"{name}.moments"], [c // 2, 1, 1])
    for source, to, n, m, weight, bias, last in (
            (f"{name}.moments", f"{name}.hidden", 2 * c, hidden, op["read"], op["read_bias"], "max(s, 0.0)"),
            (f"{name}.hidden", name, hidden, channels, op["adjust"], op["adjust_bias"], "s")):
        b.step(f"{to}.dense", wgsl(storage([("P", "array<u32>"), ("X", "array<f32>"), ("Y", "array<f32>")]) + """
${HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${m}u) { return; }
  var s = w1(${bias}u + id.x);
  for (var i = 0u; i < ${n}u; i++) { s += w1(${weight}u + id.x * ${n}u + i) * X[i]; }
  Y[id.x] = ${last};
}""", m=m, n=n, weight=weight, bias=bias, last=last), ["P", source, to], [math.ceil(m / 64), 1, 1])


def _up(b: Builder, op: dict, output: str) -> None:
    """`places` holds, for each output channel and each of the 4 places a cell becomes, the input
    channel it comes from, and `scale` the input channels' gains."""
    _, h, w = b.shape(op["in"])
    cout, H, W = b.shape(op["out"])
    b.buffer(f"{op['name']}.source", 16 * cout, init="words", words=op["places"])
    b.step(op["name"], wgsl(storage([("P", "array<u32>"), ("X", "array<u32>"), ("Y", "array<u32>"),
                                     ("U", "array<u32>")]) + """
${HELPERS}
fn cell(c: u32, y: i32, x: i32) -> f32 {
  let s = U[4u * c + u32(y & 1) * 2u + u32(x & 1)];
  return unpack2x16float(X[(s >> 1u) * ${hw}u + u32(y >> 1u) * ${w}u + u32(x >> 1u)])[s & 1u] * w1(${scale}u + s);
}
fn blurred(c: u32, y: i32, x: i32) -> f32 {
  var s = 0.0;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let v = y + dy; let u = x + dx;
    if (v < 0 || v >= ${H} || u < 0 || u >= ${W}) { continue; }
    s += cell(c, v, u) * f32((2 - abs(dy)) * (2 - abs(dx)));
  } }
  return s / 16.0;
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${W}u || id.y >= ${H}u) { return; }
  let y = i32(id.y); let x = i32(id.x);
  Y[id.z * ${HW}u + id.y * ${W}u + id.x] = pack2x16float(vec2f(blurred(2u * id.z, y, x), blurred(2u * id.z + 1u, y, x)));
}""", hw=h * w, w=w, H=H, W=W, HW=H * W, scale=op["scale"]),
           ["P", op["in"], op["out"], f"{op['name']}.source"], [math.ceil(W / 8), math.ceil(H / 8), cout // 2])
