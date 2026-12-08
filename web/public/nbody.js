// All inference runs in the browser. aiStep mirrors model.py, rk4Step mirrors sim.py.
// A state is { n, m: Float64Array(n), x: Float64Array(3n), v: Float64Array(3n) }.

export function makeState(bodies) {
  const n = bodies.length;
  const s = { n, m: new Float64Array(n), x: new Float64Array(3 * n), v: new Float64Array(3 * n) };
  bodies.forEach((b, i) => {
    s.m[i] = b.m;
    for (let k = 0; k < 3; k++) {
      s.x[3 * i + k] = b.p[k] ?? 0;
      s.v[3 * i + k] = b.v[k] ?? 0;
    }
  });
  return s;
}

export function loadModel(json) {
  const layers = json.layers.map((l) => ({
    inputs: l.w[0].length,
    outputs: l.w.length,
    w: Float64Array.from(l.w.flat()),
    b: Float64Array.from(l.b),
    out: new Float64Array(l.w.length),
  }));
  return { dt: json.dt, eps: json.eps, maxBodies: json.maxBodies, layers, input: new Float64Array(4) };
}

function mlp(model) {
  let a = model.input;
  const last = model.layers.length - 1;
  for (let l = 0; l <= last; l++) {
    const { inputs, outputs, w, b, out } = model.layers[l];
    for (let o = 0; o < outputs; o++) {
      let sum = b[o];
      const row = o * inputs;
      for (let i = 0; i < inputs; i++) sum += w[row + i] * a[i];
      out[o] = l === last ? sum : sum / (1 + Math.exp(-sum));
    }
    a = out;
  }
  return a;
}

export function aiStep(model, s) {
  const { n, m, x, v } = s;
  const { dt, eps, input } = model;
  const dv = new Float64Array(3 * n);
  const dq = new Float64Array(3 * n);
  const r = [0, 0, 0];
  const w = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let r2 = 0, rw = 0, w2 = 0;
      for (let k = 0; k < 3; k++) {
        r[k] = x[3 * j + k] - x[3 * i + k];
        w[k] = v[3 * j + k] - v[3 * i + k];
        r2 += r[k] * r[k];
        rw += r[k] * w[k];
        w2 += w[k] * w[k];
      }
      input[0] = Math.log(r2 + eps * eps);
      input[1] = Math.asinh(rw);
      input[2] = Math.log(w2 + 0.01);
      input[3] = Math.log(m[i] + m[j] + 0.01);
      const out = mlp(model);
      const mag = Math.exp(Math.min(8, Math.max(-12, out[0])));
      for (let k = 0; k < 3; k++) {
        const kick = dt * mag * (r[k] + dt * out[1] * w[k]);
        const drift = 0.5 * dt * dt * mag * (out[2] * r[k] + dt * out[3] * w[k]);
        dv[3 * i + k] += m[j] * kick;
        dv[3 * j + k] -= m[i] * kick;
        dq[3 * i + k] += m[j] * drift;
        dq[3 * j + k] -= m[i] * drift;
      }
    }
  }
  for (let k = 0; k < 3 * n; k++) {
    x[k] += v[k] * dt + dq[k];
    v[k] += dv[k];
  }
}

function accel(n, m, x, eps) {
  const a = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const rx = x[3 * j] - x[3 * i], ry = x[3 * j + 1] - x[3 * i + 1], rz = x[3 * j + 2] - x[3 * i + 2];
      const d = rx * rx + ry * ry + rz * rz + eps * eps;
      const inv = 1 / (d * Math.sqrt(d));
      a[3 * i] += m[j] * inv * rx; a[3 * i + 1] += m[j] * inv * ry; a[3 * i + 2] += m[j] * inv * rz;
      a[3 * j] -= m[i] * inv * rx; a[3 * j + 1] -= m[i] * inv * ry; a[3 * j + 2] -= m[i] * inv * rz;
    }
  }
  return a;
}

export function rk4Step(model, s, substeps = 10) {
  const { n, m, x, v } = s;
  const h = model.dt / substeps;
  const add = (p, q, c) => p.map((value, k) => value + c * q[k]);
  for (let step = 0; step < substeps; step++) {
    const k1v = accel(n, m, x, model.eps);
    const v2 = add(v, k1v, h / 2);
    const k2v = accel(n, m, add(x, v, h / 2), model.eps);
    const v3 = add(v, k2v, h / 2);
    const k3v = accel(n, m, add(x, v2, h / 2), model.eps);
    const v4 = add(v, k3v, h);
    const k4v = accel(n, m, add(x, v3, h), model.eps);
    for (let k = 0; k < 3 * n; k++) {
      x[k] += (h / 6) * (v[k] + 2 * v2[k] + 2 * v3[k] + v4[k]);
      v[k] += (h / 6) * (k1v[k] + 2 * k2v[k] + 2 * k3v[k] + k4v[k]);
    }
  }
}

export function energy(model, s) {
  const { n, m, x, v } = s;
  let e = 0;
  for (let i = 0; i < n; i++) {
    e += 0.5 * m[i] * (v[3 * i] ** 2 + v[3 * i + 1] ** 2 + v[3 * i + 2] ** 2);
    for (let j = i + 1; j < n; j++) {
      let r2 = model.eps ** 2;
      for (let k = 0; k < 3; k++) r2 += (x[3 * j + k] - x[3 * i + k]) ** 2;
      e -= (m[i] * m[j]) / Math.sqrt(r2);
    }
  }
  return e;
}

export function snapshot(s) {
  return Array.from({ length: s.n }, (_, i) => ({
    p: [s.x[3 * i], s.x[3 * i + 1], s.x[3 * i + 2]],
    v: [s.v[3 * i], s.v[3 * i + 1], s.v[3 * i + 2]],
  }));
}

const MAX_STEPS = 2000;

const isVector = (a) =>
  Array.isArray(a) && (a.length === 2 || a.length === 3) && a.every((c) => Number.isFinite(c) && Math.abs(c) <= 100);

// JSON in, JSON out. Throws on invalid input.
export function predict(model, input) {
  const { bodies, steps = 100, every = 1, compare = false } = input ?? {};
  if (!Array.isArray(bodies) || bodies.length < 2 || bodies.length > model.maxBodies) {
    throw new Error(`bodies must be an array of 2 to ${model.maxBodies} items`);
  }
  for (const b of bodies) {
    if (!b || !(Number.isFinite(b.m) && b.m > 0 && b.m <= 10) || !isVector(b.p) || !isVector(b.v)) {
      throw new Error("each body needs m (0 < m <= 10), p and v (2 or 3 numbers, |value| <= 100)");
    }
  }
  if (!Number.isInteger(steps) || steps < 1 || steps > MAX_STEPS) throw new Error(`steps must be an integer 1..${MAX_STEPS}`);
  if (!Number.isInteger(every) || every < 1) throw new Error("every must be a positive integer");

  const ai = makeState(bodies);
  const rk = compare ? makeState(bodies) : null;
  const frames = [];
  for (let step = 1; step <= steps; step++) {
    aiStep(model, ai);
    if (rk) rk4Step(model, rk);
    if (step % every === 0 || step === steps) {
      const frame = { t: step * model.dt, bodies: snapshot(ai) };
      if (rk) frame.rk4 = snapshot(rk);
      frames.push(frame);
    }
  }
  return { dt: model.dt, softening: model.eps, G: 1, frames };
}
