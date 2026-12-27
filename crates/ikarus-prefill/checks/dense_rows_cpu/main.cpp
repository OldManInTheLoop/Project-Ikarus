// Rechnet kernels/esimd_dense.hpp auf der CPU, ohne Karte: 5 bis 8 Zeilen in einem Start gegen jede Zeile allein und gegen den
// Viererblock, Bit für Bit. sycl/ bildet dafür die nötigen ESIMD-Befehle nach. Zufallsgewichte, kleine Formen, alle Formate.
// Prüft die Rechnung im Quelltext. Ob die Karte ebenso rundet, prüft flash_dense_bench.
// Aufruf: ./run.sh
#include "esimd_dense.hpp"
#include <cstdio>
#include <random>
#include <thread>
static void run(uint32_t groups, uint32_t local, const std::function<void(sycl::nd_item<1>)> &f) {
    const uint32_t lanes = local > 1 ? 1 : 4;
    std::vector<std::unique_ptr<sycl::Grp>> g;
    std::vector<std::jthread> th;
    for (uint32_t i = 0; i < lanes; ++i) g.push_back(std::make_unique<sycl::Grp>(local));
    for (uint32_t a = 0; a < lanes; ++a) for (uint32_t l = 0; l < local; ++l) th.emplace_back([&, a, l] {
        sycl::grp = g[a].get(); sycl::lid = l;
        for (uint32_t i = a; i < groups; i += lanes) { sycl::gid = i; f({}); if (local > 1) barrier(); }
    });
}
static int bad = 0, cases = 0;
static std::mt19937_64 rng(5);
constexpr float CANARY = 12345.678f;
template <class K1, class K4, class K> void check(const char *name, int T, uint32_t n, uint32_t k, const std::vector<float> &x, K1 one, K4 four, K many) {
    std::vector<float> a(8 * n + 64, CANARY), b = a, c = a;
    many(x.data(), a.data());
    for (int t = 0; t < T; ++t) one(x.data() + (size_t)t * k, b.data() + (size_t)t * n);
    four(x.data(), c.data());
    size_t d1 = 0, d4 = 0, out = 0, nan = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i >= (size_t)T * n) { out += a[i] != CANARY; continue; }
        d1 += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]); nan += !std::isfinite(a[i]) || a[i] == CANARY;
        if (i < 4 * (size_t)n) d4 += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(c[i]);
    }
    ++cases; const bool ok = !d1 && !d4 && !out && !nan; bad += !ok;
    printf("%-18s %u Zeilen %5u -> %-5u gegen einzeln %zu, gegen Viererblock %zu, daneben %zu, ungueltig %zu  %s\n", name, T, k, n, d1, d4, out, nan, ok ? "bitgleich" : "FEHLER");
}
int main() {
    std::uniform_real_distribution<float> u(-1, 1);
    std::vector<float> x(8 * 10240); for (auto &v : x) v = u(rng) * (rng() % 50 == 0 ? 30 : 1);
    std::vector<uint8_t> tab(33920); for (auto &b : tab) b = rng() % 4 * 18 + 7;
    std::vector<uint8_t> w;
    auto fill = [&](size_t bytes, int nb, std::initializer_list<int> scales) {
        w.resize(bytes + 256); for (size_t i = 0; i + 8 <= w.size(); i += 8) { uint64_t r = rng(); memcpy(&w[i], &r, 8); }
        for (size_t b = 0; b + nb <= bytes; b += nb) for (int o : scales) { sycl::half h = u(rng) * 0.01f; memcpy(&w[b + o], &h, 2); }
    };
#define FMT(F, T, NAME, SCALES) { \
        uint32_t n = 36, k = 2560; fill((size_t)n * (k / 256) * NB[F], NB[F], SCALES); \
        auto K = [&](auto t, const float *a, float *o) { run(n, 1, [&](auto it) { dense<F, decltype(t)::value, 1>(it, w.data(), a, o, tab.data(), n, k); }); }; \
        check(NAME " einzeln", T, n, k, x, [&](auto a, auto o) { K(std::integral_constant<int, 1>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, 4>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, T>{}, a, o); }); \
        auto V = [&](auto t, const float *a, float *o) { run((n + 1) / 2, 1, [&](auto it) { wave<F, decltype(t)::value>(it, w.data(), a, o, tab.data(), n, k); }); }; \
        check(NAME " Welle", T, n, k, x, [&](auto a, auto o) { V(std::integral_constant<int, 1>{}, a, o); }, [&](auto a, auto o) { V(std::integral_constant<int, 4>{}, a, o); }, [&](auto a, auto o) { V(std::integral_constant<int, T>{}, a, o); }); } \
    { uint32_t n = 20, k = 6144; fill((size_t)n * (k / 256) * NB[F], NB[F], SCALES); \
        auto K = [&](auto t, const float *a, float *o) { run(n / 5, 2, [&](auto it) { pair<F, decltype(t)::value>(it, w.data(), a, o, tab.data(), n, k); }); }; \
        check(NAME " Paar", T, n, k, x, [&](auto a, auto o) { K(std::integral_constant<int, 1>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, 4>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, T>{}, a, o); }); }
#define L(...) (std::initializer_list<int>{__VA_ARGS__})
#define ROWS(T) FMT(Q6K, T, "Q6_K", L(208)) FMT(Q5K, T, "Q5_K", L(0, 2)) FMT(Q4K, T, "Q4_K", L(0, 2)) FMT(XS4, T, "IQ4_XS", L(0)) FMT(S3, T, "IQ3_S", L(0)) BF(T)
#define BFK(NAME, T, N, KK, GROUPS, LOCAL, CALL) { uint32_t n = N, k = KK; \
        std::vector<uint16_t> bw((size_t)n * k + 128); for (auto &h : bw) h = std::bit_cast<uint32_t>(u(rng) * 0.1f) >> 16; \
        auto K = [&](auto t, const float *a, float *o) { constexpr int Z = decltype(t)::value; run(GROUPS, LOCAL, [&](auto it) { CALL; }); }; \
        check(NAME, T, n, k, x, [&](auto a, auto o) { K(std::integral_constant<int, 1>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, 4>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, T>{}, a, o); }); }
#define SH(NAME, T, Q, B) { uint32_t n = 40, k = 640; fill((size_t)n * k / B * 18, 18, L(0)); \
        auto K = [&](auto t, const float *a, float *o) { run(n / 4, 1, [&](auto it) { shared_down<Q, decltype(t)::value>(it, w.data(), a, o, n); }); }; \
        check(NAME, T, n, k, x, [&](auto a, auto o) { K(std::integral_constant<int, 1>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, 4>{}, a, o); }, [&](auto a, auto o) { K(std::integral_constant<int, T>{}, a, o); }); }
#define BF(T) BFK("BF16 fein", T, 36, 2560, n, 1, (dense_bf16<Z, 1>(it, bw.data(), a, o, n, k))) \
        BFK("BF16 vier", T, 64, 320, n / 4, 1, (dense_bf16<Z, 4>(it, bw.data(), a, o, n, k))) \
        BFK("BF16 breit", T, 20, 10240, n / 4, 16, (wide_bf16<Z>(it, bw.data(), a, o, n, k))) \
        SH("Q2_0 Shared", T, true, 64) SH("IQ4_NL Shared", T, false, 32)
    ROWS(5) ROWS(6) ROWS(7) ROWS(8)
    printf("%d Faelle, %d Fehler\n", cases, bad);
    return bad != 0;
}
