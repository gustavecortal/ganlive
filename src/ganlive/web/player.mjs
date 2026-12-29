// A ganlive performance in a browser: what `ganlive play` runs each frame, on WebGPU. Models
// load from their program and weights (`runner.mjs`), the beat comes from MIDI clock or a
// BPM, drum hits from MIDI notes, and the dials from the preset, its rules and whatever holds
// them (the page's sliders, the machine's knobs and pads). A page draws the controls; this
// file owns none of them.

import { MusicalClock } from "./clock.mjs";
import { Layout, perModel, Settings } from "./dials.mjs";
import { NoteFeatures } from "./midi.mjs";
import { DEFAULT, PresetRunner } from "./presets.mjs";
import { loadModel, screen, weightsFile } from "./runner.mjs";
import { MOST_LOGGED } from "./take.mjs";
import { SlerpWalk, stylePush } from "./walk.mjs";

const equal = (a, b) => a === b || (!!a && !!b && a.every((v, i) => v === b[i]));

/** The most the clock moves in one frame, so a stalled frame does not jump the picture. */
const LONGEST_STEP_S = 0.25;
/** Frames on the card at most, so a GPU slower than the screen never builds a queue. */
const DEPTH = 2;
/** Frames beyond DEPTH in a browser that says late when one is done (`reportsLate`): with fewer,
 *  Firefox draws lichen at 39 to 85 frames a second rather than 97. */
const UNREPORTED = 4;
/** A model slower than this, in ms a frame, gets one instead, or its queue holds up the page. */
const SLOW = 1000 / 30;
/** The devices `gpu` opened in such a browser. */
const late = new WeakSet();
/** The holder the page's sliders hold dials under, above knobs and pads. */
export const HAND = "console";
export const HAND_PRIORITY = 10;

/** A WebGPU device with the adapter's largest buffers, which a 3072x2048 layer needs. */
export async function gpu() {
  if (!navigator.gpu)
    throw new Error("This browser has no WebGPU. Recent Chrome, Edge, Safari and Firefox have it.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU found no graphics card to use.");
  const { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage } = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage } });
  if (await reportsLate(device)) late.add(device);
  return device;
}

/** Whether this browser says late that work is done. Chrome and Safari say so at once. Firefox
 *  polls, every 100 ms on an idle card and sooner on a busy one, so this is asked before any
 *  work is on it, and before shaders compile, which delays Chrome's answer too. The first answer
 *  is not counted: it can come at any point of a poll, so early in Firefox. The next ones start
 *  right after a poll. */
async function reportsLate(device) {
  for (let i = 0; i < 3; i++) {
    const t = performance.now();
    device.queue.submit([]);
    await device.queue.onSubmittedWorkDone();
    if (i > 0 && performance.now() - t < 40) return false;
  }
  return true;
}

/** One model ready to play: its program (`base` + program.json) and weights, its dials, and
 *  its latent directions. `onStage` is told "download", "compile" and "draw" as each begins:
 *  the first frame is drawn here, since some drivers finish a pipeline only when it first
 *  runs (in Firefox, lichen's first frames took 300 ms each). */
export async function loadPlayable(device, base, name, { onProgress, onStage, format = navigator.gpu.getPreferredCanvasFormat() } = {}) {
  const get = async (file) => {
    let got;
    try {
      got = await fetch(`${base}${file}`);
    } catch (e) {
      throw new Error(`The model did not download (${e.message}). Check the connection and try again.`);
    }
    if (!got.ok) throw new Error(`The model did not download (${file}: HTTP ${got.status}).`);
    return got;
  };
  const program = await (await get("program.json")).json();
  if (!program.knobs || !program.screen) throw new Error(`${name}: this program predates the web player; convert it again`);
  // A host that has the program naming 8-bit weights but not the file yet (it is uploaded beside weights.bin) still
  // plays, from the 16-bit file.
  const eight = program.int8 && await get(weightsFile(program)).catch(() => null);
  const playing = program.int8 && !eight ? { ...program, int8: undefined } : program;
  const model = await loadModel(device, playing, eight || await get(weightsFile(playing)), { onProgress, onStage });
  // The first frame, drawn as the canvas will draw it, so the screen's pipeline is ready too.
  onStage?.("draw");
  const onto = screen(device, model, format);
  const target = device.createTexture({ size: [64, 64], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const first = device.createCommandEncoder();
  model.encode(first);
  onto.draw(first, target);
  device.queue.submit([first.finish()]);
  await device.queue.onSubmittedWorkDone();
  target.destroy();
  const found = program.dials?.directions;
  return {
    name, program, model, nz: program.nz, width: program.width, height: program.height,
    layout: new Layout(program.knobs),
    live: program.live,
    settings: new Settings(program.settings),
    directions: (found?.basis ?? []).map((row) => Float32Array.from(row)),
    levels: found?.levels ?? [],
    onto,
  };
}

/** The performance: one clock, one kit, one preset runner and walk, over the models loaded. */
export class Player {
  /** `canvas` shows the picture; `positions` remembers each model's held dials across
   *  switches and visits (`{get(key), set(key, value)}`). */
  constructor(device, canvas, { fps = 60, bpm = 130, notes = null, channels = null, positions = null } = {}) {
    Object.assign(this, { device, canvas, fps, positions });
    this.clock = new MusicalClock(bpm);
    this.features = new NoteFeatures(12, channels, notes);
    this.models = [];
    this.index = -1;
    this.runner = null;
    this.walk = null;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context = canvas.getContext("webgpu");
    this.context.configure({ device, format: this.format, alphaMode: "opaque" });
    this.pending = 0;
    this.late = late.has(device);
    /** The usual ms between two drawn frames, and when the last was drawn. */
    this.every = 1000 / 60;
    this.drawn = null;
    this.last = null;
    this.shown = null;
    /** A take, while recording (`take.Recording`). */
    this.tap = null;
    this.redraw = true;
    this.stats = { frames: 0, since: performance.now(), fps: 0, ms: 0 };
  }

  get current() {
    return this.models[this.index];
  }

  /** Which note (`kit.parseNotes`), or which channel (`parseTrackChannels`), is which drum. */
  setKit(notes, channels) {
    this.features = new NoteFeatures(12, channels, notes);
    if (!this.runner) return;
    this.runner.channelOf = this.features.channelOf();
    this.runner.load(this.runner.preset);
  }

  /** Add a loaded model (`loadPlayable`); the first one starts playing. */
  add(entry) {
    this.models.push(entry);
    if (this.index < 0) {
      this.runner = new PresetRunner(DEFAULT, this.features.channelOf(), this.fps, entry.layout, this.features.n);
      this.walk = new SlerpWalk(entry.nz, this.runner.walk);
      this.use(0);
    }
    return this.models.length - 1;
  }

  /** Play model `index`. The page's holds on the outgoing model's own dials are kept with it
   *  and those on the incoming one come back. */
  use(index) {
    const was = this.current;
    if (was) this.stash(was);
    this.index = index;
    const m = this.current;
    this.runner.useModel(m);
    this.runner.walk.directions = m.directions;
    this.walk.retarget(m.nz);
    this.recall(m);
    this.fit();
  }

  /** The canvas is shown `w` x `h` device pixels big: draw it at that many pixels, never
   *  more than the model draws. */
  show(w, h) {
    this.box = [w, h];
    this.fit();
  }

  fit() {
    const m = this.current;
    if (m && this.box) {
      const s = Math.min(1, this.box[0] / m.width, this.box[1] / m.height);
      this.canvas.width = Math.max(1, Math.round(m.width * s));
      this.canvas.height = Math.max(1, Math.round(m.height * s));
    }
    this.redraw = true;
  }

  stash(m) {
    if (!this.positions) return;
    const mine = new Set(perModel(m.layout));
    const held = Object.fromEntries(Object.entries(this.runner.heldBy(HAND)).filter(([n]) => mine.has(n)));
    this.positions.set(m.name, held);
    for (const name of Object.keys(held)) this.runner.free(HAND, name);
  }

  recall(m) {
    const back = this.positions?.get(m.name);
    if (!back) return;
    const mine = new Set(perModel(m.layout));
    const found = Object.fromEntries(Object.entries(back).filter(([n]) => mine.has(n)));
    if (Object.keys(found).length) this.runner.hold(HAND, { ...this.runner.heldBy(HAND), ...found }, HAND_PRIORITY);
  }

  /** Whether the card has enough to draw: skip a frame rather than queue it, which would hold up
   *  the page around it. */
  get behind() {
    return this.pending >= DEPTH + (this.late ? (this.every > SLOW ? 1 : UNREPORTED) : 0);
  }

  /** The animation frame at `now` (ms, a requestAnimationFrame time). Returns whether it drew.
   *
   *  While recording, the take sets the time: the drums, the dials and the beat are worked out at
   *  each frame of the take, at that frame's own time (`take.next`), and logged, which costs the
   *  card nothing, so the take has every frame, evenly spaced, whatever the card or the screen.
   *  The newest is the one shown. */
  frame(now) {
    const m = this.current;
    if (!m) return false;
    const take = this.tap;
    if (!take) return this.step(m, now);
    let logged = false;
    for (let n = 0, at; n < MOST_LOGGED && (at = take.next(now)) !== null; n++) {
      this.update(m, at);
      take.log(m, this.walk, m.settings);
      logged = true;
    }
    if (!logged || this.behind) return false;
    this.draw(m);
    return true;
  }

  /** The drums, the dials and the beat at `now`, then the picture, unless the card is behind or
   *  nothing changed. */
  step(m, now) {
    this.update(m, now);
    if (this.behind) return false;
    const same = !this.redraw && !m.settings.changed && this.shown && equal(this.shown, this.latent)
      && equal(this.shownPush, this.push);
    if (same) return false;
    this.draw(m);
    return true;
  }

  /** The drums, the dials and the beat at `now`: the latent and settings model `m` would draw
   *  then. */
  update(m, now) {
    const dt = this.last === null ? 0 : (now - this.last) / 1000;
    this.last = now;
    const features = this.features;
    features.tick(now / 1000);
    this.runner.observe(features.drain());
    this.runner.apply(features.since, features.features(), m.settings);
    this.clock.advance(Math.min(dt, LONGEST_STEP_S));
    this.latent = this.walk.latent(this.clock.beats);
    const { directions, amounts } = this.walk.cfg;
    this.push = m.model.pushWidth ? stylePush(directions, amounts, m.model.pushWidth) : null;
  }

  /** The last update's picture, on the screen. */
  draw(m) {
    this.redraw = false;
    this.shown = this.latent;
    this.shownPush = this.push;
    m.model.setLatent(this.latent);
    if (this.push) m.model.setPush(this.push);
    if (m.settings.changed) {
      m.model.setSettings(m.settings.sent);
      m.settings.changed = false;
    }
    const encoder = this.device.createCommandEncoder();
    m.model.encode(encoder);
    m.onto.draw(encoder, this.context.getCurrentTexture());
    this.device.queue.submit([encoder.finish()]);
    this.pending++;
    const t = performance.now();
    if (this.drawn !== null) this.every += 0.1 * (Math.min(t - this.drawn, 100) - this.every);
    this.drawn = t;
    this.device.queue.onSubmittedWorkDone().then(() => {
      this.pending--;
      this.stats.ms = 0.9 * this.stats.ms + 0.1 * (performance.now() - t);
    });
    const s = this.stats;
    s.frames++;
    if (this.last - s.since > 1000) {
      s.fps = (s.frames * 1000) / (this.last - s.since);
      s.frames = 0;
      s.since = this.last;
    }
  }

  /** The picture now, as a PNG at the model's own size. */
  async picture() {
    const m = this.current;
    const size = m.width * m.height * 4;
    const read = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(m.model.output, 0, read, 0, size);
    this.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const pixels = new ImageData(new Uint8ClampedArray(read.getMappedRange().slice(0)), m.width, m.height);
    read.destroy();
    const still = new OffscreenCanvas(m.width, m.height);
    still.getContext("2d").putImageData(pixels, 0, 0);
    return still.convertToBlob({ type: "image/png" });
  }

  stop() {
    this.context.unconfigure();
    for (const m of this.models) m.model.destroy();
    this.models = [];
    this.index = -1;
  }
}
