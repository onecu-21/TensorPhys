// Compares the C++ binary's output with the browser implementation. Run inside WSL/Linux: node cpp/check.mjs
// or from Windows: node cpp/check.mjs wsl
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { loadModel, predict } from "../web/public/nbody.js";

const model = loadModel(JSON.parse(readFileSync(new URL("../web/public/weights.json", import.meta.url))));
let seed = 1;
const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647) * 2 - 1;
const systems = [2, 3, 5, 8].map((n) => ({
  bodies: Array.from({ length: n }, () => ({ m: 1 + 0.5 * random(), p: [random(), random(), random()], v: [0.4 * random(), 0.4 * random(), 0] })),
  steps: 21, every: 10, compare: true,
}));

// `node cpp/check.mjs wsl [shell command]`: run the binary inside WSL; the default command uses the oneAPI build.
const command = process.argv[2] === "wsl"
  ? ["wsl", ["-d", "Ubuntu", "--cd", "/mnt/c/dev/nbody-ai", "--", "bash", "-c",
      process.argv[3] ?? "source /opt/intel/oneapi/setvars.sh >/dev/null && cpp/build/tensorphys web/public/weights.json"]]
  : ["cpp/build/tensorphys", ["web/public/weights.json"]];
const output = JSON.parse(execFileSync(command[0], command[1], { input: JSON.stringify(systems), stdio: ["pipe", "pipe", "inherit"] }));

let worst = 0, values = 0;
systems.forEach((system, s) => {
  const expected = predict(model, system);
  if (output[s].frames.length !== expected.frames.length) throw new Error("frame count differs");
  expected.frames.forEach((frame, f) => {
    if (Math.abs(output[s].frames[f].t - frame.t) > 1e-6) throw new Error("time differs");
    for (const key of ["bodies", "rk4"]) {
      frame[key].forEach((body, i) => ["p", "v"].forEach((field) => body[field].forEach((value, k) => {
        worst = Math.max(worst, Math.abs(output[s].frames[f][key][i][field][k] - value));
        values++;
      })));
    }
  });
});
console.log({ systems: systems.length, values, worstDifference: worst });
if (!(worst < 1e-4)) process.exit(1);
