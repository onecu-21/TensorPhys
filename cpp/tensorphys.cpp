// TensorPhys N-body inference in C++/SYCL. Same JSON format as the web demo.
//
//   tensorphys [weights.json] < input.json > output.json
//
// input:  {"bodies":[{"m":1,"p":[x,y,z],"v":[vx,vy,vz]},...],"steps":100,"every":20,"compare":true}
//         or an array of such objects; the systems then run in parallel, one work-item each.
// The device follows SYCL's default selection (override with ONEAPI_DEVICE_SELECTOR).
// The math mirrors web/public/nbody.js, in float32.
#include <sycl/sycl.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "third_party/json.hpp"

using json = nlohmann::json;

namespace {

constexpr int MAX_N = 8;
constexpr int MAX_WIDTH = 64;
constexpr int MAX_LAYERS = 8;
constexpr int MAX_STEPS = 2000;
constexpr size_t MAX_SYSTEMS = 100000;
constexpr size_t MAX_OUTPUT_FLOATS = 20'000'000;
constexpr int RK4_SUBSTEPS = 10;

struct Net {
  int layers = 0;
  int size[MAX_LAYERS + 1] = {};
  float dt = 0, eps = 0;
};

struct System {
  float m[MAX_N], x[3 * MAX_N], v[3 * MAX_N];
  int n, steps, every, compare;
  size_t offset;  // first float of this system's frames in the output
};

// Weights are stored layer by layer: matrix (row per output), then bias.
void mlp(const Net& net, const float* w, const float* input, float* out) {
  float a[MAX_WIDTH], b[MAX_WIDTH];
  for (int i = 0; i < net.size[0]; i++) a[i] = input[i];
  for (int l = 0; l < net.layers; l++) {
    const int in = net.size[l], n = net.size[l + 1];
    const float* bias = w + in * n;
    for (int o = 0; o < n; o++) {
      float sum = bias[o];
      for (int i = 0; i < in; i++) sum += w[o * in + i] * a[i];
      b[o] = l == net.layers - 1 ? sum : sum / (1.0f + sycl::exp(-sum));
    }
    for (int o = 0; o < n; o++) a[o] = b[o];
    w = bias + n;
  }
  for (int o = 0; o < net.size[net.layers]; o++) out[o] = a[o];
}

void ai_step(const Net& net, const float* w, int n, const float* m, float* x, float* v) {
  const float dt = net.dt, eps = net.eps;
  float dv[3 * MAX_N] = {}, dq[3 * MAX_N] = {};
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      float r[3], u[3], r2 = 0, ru = 0, u2 = 0;
      for (int k = 0; k < 3; k++) {
        r[k] = x[3 * j + k] - x[3 * i + k];
        u[k] = v[3 * j + k] - v[3 * i + k];
        r2 += r[k] * r[k];
        ru += r[k] * u[k];
        u2 += u[k] * u[k];
      }
      const float in[4] = {sycl::log(r2 + eps * eps), sycl::asinh(ru), sycl::log(u2 + 0.01f),
                           sycl::log(m[i] + m[j] + 0.01f)};
      float out[4];
      mlp(net, w, in, out);
      const float mag = sycl::exp(sycl::fmin(8.0f, sycl::fmax(-12.0f, out[0])));
      for (int k = 0; k < 3; k++) {
        const float kick = dt * mag * (r[k] + dt * out[1] * u[k]);
        const float drift = 0.5f * dt * dt * mag * (out[2] * r[k] + dt * out[3] * u[k]);
        dv[3 * i + k] += m[j] * kick;
        dv[3 * j + k] -= m[i] * kick;
        dq[3 * i + k] += m[j] * drift;
        dq[3 * j + k] -= m[i] * drift;
      }
    }
  }
  for (int k = 0; k < 3 * n; k++) {
    x[k] += v[k] * dt + dq[k];
    v[k] += dv[k];
  }
}

void accel(int n, const float* m, const float* x, float eps, float* a) {
  for (int k = 0; k < 3 * n; k++) a[k] = 0;
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      float r[3], d = eps * eps;
      for (int k = 0; k < 3; k++) {
        r[k] = x[3 * j + k] - x[3 * i + k];
        d += r[k] * r[k];
      }
      const float inv = 1.0f / (d * sycl::sqrt(d));
      for (int k = 0; k < 3; k++) {
        a[3 * i + k] += m[j] * inv * r[k];
        a[3 * j + k] -= m[i] * inv * r[k];
      }
    }
  }
}

void rk4_step(const Net& net, int n, const float* m, float* x, float* v) {
  const float h = net.dt / RK4_SUBSTEPS;
  const int d = 3 * n;
  float a1[3 * MAX_N], a2[3 * MAX_N], a3[3 * MAX_N], a4[3 * MAX_N];
  float p[3 * MAX_N], v2[3 * MAX_N], v3[3 * MAX_N], v4[3 * MAX_N];
  for (int s = 0; s < RK4_SUBSTEPS; s++) {
    accel(n, m, x, net.eps, a1);
    for (int k = 0; k < d; k++) { v2[k] = v[k] + h / 2 * a1[k]; p[k] = x[k] + h / 2 * v[k]; }
    accel(n, m, p, net.eps, a2);
    for (int k = 0; k < d; k++) { v3[k] = v[k] + h / 2 * a2[k]; p[k] = x[k] + h / 2 * v2[k]; }
    accel(n, m, p, net.eps, a3);
    for (int k = 0; k < d; k++) { v4[k] = v[k] + h * a3[k]; p[k] = x[k] + h * v3[k]; }
    accel(n, m, p, net.eps, a4);
    for (int k = 0; k < d; k++) {
      x[k] += h / 6 * (v[k] + 2 * v2[k] + 2 * v3[k] + v4[k]);
      v[k] += h / 6 * (a1[k] + 2 * a2[k] + 2 * a3[k] + a4[k]);
    }
  }
}

int frame_count(int steps, int every) { return steps / every + (steps % every ? 1 : 0); }

Net load_net(const std::string& path, std::vector<float>& weights) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open weights file: " + path);
  const json j = json::parse(file);
  Net net;
  net.dt = j.at("dt");
  net.eps = j.at("eps");
  const json& layers = j.at("layers");
  net.layers = static_cast<int>(layers.size());
  if (net.layers < 1 || net.layers > MAX_LAYERS) throw std::runtime_error("unsupported layer count");
  for (int l = 0; l < net.layers; l++) {
    const json& w = layers[l].at("w");
    const size_t in = w.at(0).size(), out = w.size();
    if (in > MAX_WIDTH || out > MAX_WIDTH) throw std::runtime_error("layer too wide");
    if (l == 0) net.size[0] = static_cast<int>(in);
    if (net.size[l] != static_cast<int>(in) || layers[l].at("b").size() != out)
      throw std::runtime_error("inconsistent layer shapes");
    net.size[l + 1] = static_cast<int>(out);
    for (const json& row : w) {
      if (row.size() != in) throw std::runtime_error("inconsistent layer shapes");
      for (const json& value : row) weights.push_back(value.get<float>());
    }
    for (const json& value : layers[l].at("b")) weights.push_back(value.get<float>());
  }
  if (net.size[0] != 4 || net.size[net.layers] != 4) throw std::runtime_error("network must map 4 -> 4");
  return net;
}

void read_vector(const json& a, float* out) {
  if (!a.is_array() || (a.size() != 2 && a.size() != 3))
    throw std::runtime_error("p and v must be arrays of 2 or 3 numbers");
  for (size_t k = 0; k < 3; k++) {
    const double c = k < a.size() ? a[k].get<double>() : 0.0;
    if (!(std::abs(c) <= 100)) throw std::runtime_error("|p| and |v| components must be <= 100");
    out[k] = static_cast<float>(c);
  }
}

int read_int(const json& j, const char* key, int fallback, int low, int high) {
  if (!j.contains(key)) return fallback;
  const json& value = j.at(key);
  if (!value.is_number_integer() || value.get<long long>() < low || value.get<long long>() > high)
    throw std::runtime_error(std::string(key) + " must be an integer " + std::to_string(low) + ".." + std::to_string(high));
  return value.get<int>();
}

System read_system(const json& j) {
  if (!j.is_object() || !j.contains("bodies")) throw std::runtime_error("each system needs bodies");
  const json& bodies = j.at("bodies");
  if (!bodies.is_array() || bodies.size() < 2 || bodies.size() > MAX_N)
    throw std::runtime_error("bodies must be an array of 2 to 8 items");
  System s{};
  s.n = static_cast<int>(bodies.size());
  s.steps = read_int(j, "steps", 100, 1, MAX_STEPS);
  s.every = read_int(j, "every", 1, 1, 1'000'000);
  s.compare = j.value("compare", false) ? 1 : 0;
  for (int i = 0; i < s.n; i++) {
    const double m = bodies[i].at("m").get<double>();
    if (!(m > 0 && m <= 10)) throw std::runtime_error("each body needs m with 0 < m <= 10");
    s.m[i] = static_cast<float>(m);
    read_vector(bodies[i].at("p"), s.x + 3 * i);
    read_vector(bodies[i].at("v"), s.v + 3 * i);
  }
  return s;
}

json snapshot(const float* state, int n) {
  json bodies = json::array();
  for (int i = 0; i < n; i++) {
    const float* b = state + 6 * i;
    bodies.push_back({{"p", {b[0], b[1], b[2]}}, {"v", {b[3], b[4], b[5]}}});
  }
  return bodies;
}

void run(const std::string& weights_path) {
  std::vector<float> weights;
  const Net net = load_net(weights_path, weights);

  const json input = json::parse(std::cin);
  const bool batch = input.is_array();
  if (batch && (input.empty() || input.size() > MAX_SYSTEMS)) throw std::runtime_error("batch must hold 1..100000 systems");
  std::vector<System> systems;
  size_t total = 0;
  for (size_t i = 0; i < (batch ? input.size() : 1); i++) {
    System s = read_system(batch ? input[i] : input);
    s.offset = total;
    total += static_cast<size_t>(frame_count(s.steps, s.every)) * s.n * 6 * (1 + s.compare);
    if (total > MAX_OUTPUT_FLOATS) throw std::runtime_error("output too large: raise \"every\" or send fewer systems");
    systems.push_back(s);
  }

  std::vector<float> frames(total);
  {
    sycl::queue queue{sycl::default_selector_v, [](sycl::exception_list errors) {
      for (const auto& e : errors) std::rethrow_exception(e);
    }};
    std::cerr << "device: " << queue.get_device().get_info<sycl::info::device::name>() << "\n";
    sycl::buffer<float> w_buf(weights.data(), sycl::range<1>(weights.size()));
    sycl::buffer<System> s_buf(systems.data(), sycl::range<1>(systems.size()));
    sycl::buffer<float> f_buf(frames.data(), sycl::range<1>(frames.size()));
    queue.submit([&](sycl::handler& h) {
      sycl::accessor w(w_buf, h, sycl::read_only);
      sycl::accessor in(s_buf, h, sycl::read_only);
      sycl::accessor out(f_buf, h, sycl::write_only, sycl::no_init);
      h.parallel_for(sycl::range<1>(systems.size()), [=](sycl::id<1> id) {
        const System s = in[id];
        const float* wp = w.get_multi_ptr<sycl::access::decorated::no>().get();
        float x[3 * MAX_N], v[3 * MAX_N], rx[3 * MAX_N], rv[3 * MAX_N];
        for (int k = 0; k < 3 * s.n; k++) {
          x[k] = rx[k] = s.x[k];
          v[k] = rv[k] = s.v[k];
        }
        size_t at = s.offset;
        auto store = [&](const float* p, const float* q) {
          for (int i = 0; i < s.n; i++) {
            for (int k = 0; k < 3; k++) out[at + k] = p[3 * i + k];
            for (int k = 0; k < 3; k++) out[at + 3 + k] = q[3 * i + k];
            at += 6;
          }
        };
        for (int step = 1; step <= s.steps; step++) {
          ai_step(net, wp, s.n, s.m, x, v);
          if (s.compare) rk4_step(net, s.n, s.m, rx, rv);
          if (step % s.every == 0 || step == s.steps) {
            store(x, v);
            if (s.compare) store(rx, rv);
          }
        }
      });
    });
    queue.wait_and_throw();
  }  // buffers copy results back here

  json results = json::array();
  for (const System& s : systems) {
    json out_frames = json::array();
    const float* at = frames.data() + s.offset;
    for (int f = 0; f < frame_count(s.steps, s.every); f++) {
      const int step = std::min((f + 1) * s.every, s.steps);
      json frame = {{"t", step * static_cast<double>(net.dt)}, {"bodies", snapshot(at, s.n)}};
      at += 6 * s.n;
      if (s.compare) {
        frame["rk4"] = snapshot(at, s.n);
        at += 6 * s.n;
      }
      out_frames.push_back(std::move(frame));
    }
    results.push_back({{"dt", net.dt}, {"softening", net.eps}, {"G", 1}, {"frames", std::move(out_frames)}});
  }
  std::cout << (batch ? results : results[0]).dump() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc > 1 ? argv[1] : "weights.json");
  } catch (const std::exception& e) {
    std::cout << json{{"error", e.what()}}.dump() << "\n";
    return 1;
  }
}
