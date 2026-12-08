// Verifies the JavaScript port against PyTorch (model) and the Python RK4 (integrator).
import { readFileSync } from "node:fs";
import { aiStep, loadModel, makeState, rk4Step } from "./web/public/nbody.js";

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const model = loadModel(read("./web/public/weights.json"));
const f = read("./fixture.json");

let worstAi = 0, worstRk = 0;
f.x.forEach((xs, c) => {
  const bodies = xs.map((p, i) => ({ m: f.m[c][i], p, v: f.v[c][i] }));
  const ai = makeState(bodies), rk = makeState(bodies);
  aiStep(model, ai);
  rk4Step(model, rk);
  const diff = (a, b) => Math.max(...b.flat().map((value, k) => Math.abs(a[k] - value)));
  worstAi = Math.max(worstAi, diff(ai.x, f.aiX[c]), diff(ai.v, f.aiV[c]));
  worstRk = Math.max(worstRk, diff(rk.x, f.rkX[c]), diff(rk.v, f.rkV[c]));
});
console.log({ worstAi, worstRk });
if (!(worstAi < 1e-4 && worstRk < 1e-4)) process.exit(1);
