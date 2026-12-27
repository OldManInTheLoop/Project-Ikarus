// Q8_0-Zeilenkernel (kernels/esimd_q8.hpp) auf der CPU: gegen eine FP64-Rechnung, jede Zeile bitgleich zum Einzellauf, kein Zugriff
// hinter die Matrix (AddressSanitizer). Zufallsgewichte. Aufruf: q8.sh
#include "esimd_q8.hpp"
#include <algorithm>
#include <cstdio>
#include <random>
#include <thread>
static void run(uint32_t groups, uint32_t local, const std::function<void(sycl::nd_item<1>)> &f) {
    std::atomic<uint32_t> next{0};
    std::vector<std::jthread> th;
    for (int a = 0; a < 6; ++a) th.emplace_back([&] {
        for (uint32_t g; (g = next++) < groups;) {
            sycl::Grp grp(local);
            std::vector<std::jthread> in;
            for (uint32_t j = 0; j < local; ++j) in.emplace_back([&, j] { sycl::grp = &grp; sycl::gid = g; sycl::lid = j; f({}); });
        }
    });
}
static std::mt19937 rng(7);
static std::vector<uint8_t> weights(size_t n, size_t k, double scale) {
    std::vector<uint8_t> w(n * k / 32 * 34);
    for (size_t b = 0; b < w.size(); b += 34) {
        sycl::half d = sycl::half(scale * (0.5 + (rng() % 1000) / 1000.0)); memcpy(&w[b], &d, 2);
        for (int i = 0; i < 32; ++i) w[b + 2 + i] = uint8_t(int8_t(int(rng() % 255) - 127));
    }
    return w;
}
static std::vector<float> input(size_t n) { std::vector<float> x(n); for (auto &v : x) v = (int(rng() % 20001) - 10000) / 1e4f; return x; }
static double dot(const std::vector<uint8_t> &w, size_t row, size_t k, const float *x) {
    double s = 0;
    for (size_t b = 0; b < k / 32; ++b) { const uint8_t *p = &w[(row * (k / 32) + b) * 34]; sycl::half d; memcpy(&d, p, 2); for (int i = 0; i < 32; ++i) s += double(d) * int8_t(p[2 + i]) * x[b * 32 + i]; }
    return s;
}
static int bad = 0;
// f(T, Eingabe, Ausgabe): eine Zeile schreibt `n` Werte, Eingaben liegen je Zeile `k` auseinander.
template <class F> void check(const char *name, size_t k, size_t n, const std::vector<double> &want, const std::vector<float> &x, F f) {
    std::vector<float> one(8 * n);
    for (int t = 0; t < 8; ++t) f(std::integral_constant<int, 1>{}, x.data() + t * k, one.data() + t * n);
    double err = 0, size = 0;
    for (size_t i = 0; i < want.size(); ++i) { size = std::max(size, std::abs(want[i])); err = std::max(err, std::isfinite(one[i]) ? std::abs(one[i] - want[i]) : INFINITY); }
    size_t diff = 0;
    [&]<int... I>(std::integer_sequence<int, I...>) { ([&] {
        constexpr int T = I + 2; std::vector<float> many(T * n);     // genau passend: jeder Schreibzugriff dahinter fällt auf
        f(std::integral_constant<int, T>{}, x.data(), many.data());
        for (size_t i = 0; i < many.size(); ++i) diff += std::bit_cast<uint32_t>(many[i]) != std::bit_cast<uint32_t>(one[i]);
    }(), ...); }(std::make_integer_sequence<int, 7>{});
    const bool ok = !diff && err / size < 2e-6; bad += !ok;
    printf("%-14s Fehler gegen FP64 %.1e, abweichende Werte bei 2 bis 8 Zeilen: %zu  %s\n", name, err / size, diff, ok ? "ok" : "FALSCH"); fflush(stdout);
}
static double sig(double v) { return 1 / (1 + std::exp(-v)); }
int main() {
    { auto w = weights(8192, 256, 4e-3); auto x = input(8 * 8448); std::vector<double> want(8 * 2048);   // je Zeile 256 lo, dann 8192 xn
      for (int t = 0; t < 8; ++t) for (int i = 0; i < 2048; ++i) { double y = 0; for (int s = 0; s < 4; ++s) y += x[t * 8448 + 256 + s * 2048 + i] * sig(dot(w, s * 2048 + i, 256, &x[t * 8448])); want[t * 2048 + i] = y / 4; }
      auto go = [&]<int C>(auto t, const float *a, float *o) { constexpr int T = decltype(t)::value; std::vector<float> lo(T * 256), xn(T * 8192);
          for (int j = 0; j < T; ++j) { std::copy_n(a + j * 8448, 256, &lo[j * 256]); std::copy_n(a + j * 8448 + 256, 8192, &xn[j * 8192]); }
          run(2048 / C, 1, [&](auto it) { q8_hc_up<T, C>(it, w.data(), lo.data(), xn.data(), o); }); };
      check("HC up", 8448, 2048, want, x, [&](auto t, const float *a, float *o) { go.template operator()<2>(t, a, o); });
    }
    { auto g = weights(512, 2048, 1e-3), u = weights(512, 2048, 1e-3); auto x = input(8 * 2048); std::vector<double> want(8 * 512);
      for (int t = 0; t < 8; ++t) for (int i = 0; i < 512; ++i) { double y = dot(g, i, 2048, &x[t * 2048]); want[t * 512 + i] = y * sig(y) * dot(u, i, 2048, &x[t * 2048]); }
      auto go = [&]<int S>(auto t, const float *a, float *o) { constexpr int T = decltype(t)::value; run(512, S, [&](auto it) { q8_gate_up<T, S>(it, g.data(), u.data(), a, o); }); };
      check("Shared g/u", 2048, 512, want, x, [&](auto t, const float *a, float *o) { go.template operator()<2>(t, a, o); });
    }
    { auto w = weights(2048, 512, 1e-3); auto x = input(8 * 512); std::vector<double> want(8 * 2048);
      for (int t = 0; t < 8; ++t) for (int i = 0; i < 2048; ++i) want[t * 2048 + i] = dot(w, i, 512, &x[t * 512]);
      auto go = [&]<int R>(auto t, const float *a, float *o) { constexpr int T = decltype(t)::value; run(2048 / R, 1, [&](auto it) { q8_down<T, R>(it, w.data(), a, o); }); };
      check("Shared down", 512, 2048, want, x, [&](auto t, const float *a, float *o) { go.template operator()<2>(t, a, o); });
    }
    return bad != 0;
}
