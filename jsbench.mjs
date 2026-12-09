// Times the deployed JavaScript inference (web/public/nbody.js) for a weights file. Prints JSON.
import { readFileSync } from "node:fs";
import { aiStep, loadModel, makeState } from "./web/public/nbody.js";

const model = loadModel(JSON.parse(readFileSync(process.argv[2])));
const out = {};
for (const n of [3, 8]) {
  const bodies = Array.from({ length: n }, (_, i) => ({ m: 1, p: [Math.cos(i * 6.283 / n), Math.sin(i * 6.283 / n), 0], v: [0, 0, 0] }));
  const s = makeState(bodies);
  for (let i = 0; i < 300; i++) aiStep(model, makeState(bodies));
  const t = performance.now();
  for (let i = 0; i < 2000; i++) aiStep(model, s);
  out[n] = ((performance.now() - t) / 2000) * 1000;
}
console.log(JSON.stringify(out));
