// Rechnet kernels/esimd_direct.cpp auf der CPU, ohne Karte. Referenz: die Formeln `pair_*` aus xmx.cl und flash_experts.cl, einfach
// nachgerechnet, erst als FP16 gerundet, dann in derselben Folge summiert wie `ik_fg_mm`. Zufallsgewichte, alle Formate, 1 bis 140 Zeilen,
// Ränder. Ob die Karte ebenso rundet, prüft flash_direct_bench gegen `Xmx::product`. Aufruf: ./run.sh
#define CHECK_ON_CPU
#include "esimd_direct.cpp"
#include <cstdio>
#include <random>
static std::mt19937_64 rng(9);
static float half_at(const uint8_t *p) { sycl::half h; memcpy(&h, p, 2); return h; }
static const int NLV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// Gewicht i einer Zeile.
static sycl::half ref(Fmt f, const uint8_t *w, uint32_t i, const uint8_t *grid) {
    if (f == BF) { uint16_t h; memcpy(&h, w + i * 2, 2); return sycl::half(std::bit_cast<float>(uint32_t(h) << 16)); }
    const uint32_t nb = f == Q6K ? 210 : f == Q5K ? 176 : f == Q4K ? 144 : f == XS4 ? 136 : 110;
    const uint8_t *b = w + i / 256 * nb; i %= 256; const uint32_t g = i / 32, j = i % 32;
    if (f == Q6K) {
        int c = (b[g / 4 * 64 + g % 2 * 32 + j] >> (g % 4 / 2 * 4) & 15) | (b[128 + g / 4 * 32 + j] >> (g % 4 * 2) & 3) << 4;
        float sc = float(int8_t(b[192 + i / 16])) * half_at(b + 208);
        return sycl::half(float(c - 32) * sc);
    }
    if (f == XS4) {
        int l = (b[4 + g / 2] >> (g % 2 * 4) & 15) | (b[2 + g / 4] >> (g % 4 * 2) & 3) << 4;
        float dl = half_at(b) * float(l - 32);
        return sycl::half(float(NLV[b[8 + g * 16 + j % 16] >> (j / 16 * 4) & 15]) * dl);
    }
    if (f == S3) {
        uint32_t u = i / 4, code = b[2 + u] | (b[66 + g] >> (u % 8) & 1) << 8;
        float sc = half_at(b) * float(1 + 2 * (b[106 + g / 2] >> (g % 2 * 4) & 15));
        float m = grid[code * 4 + i % 4]; if (b[74 + i / 8] >> (i % 8) & 1) m = -m;
        return sycl::half(m * sc);
    }
    const int hi = f == Q5K; const uint8_t *s = b + 4;
    uint32_t a = g < 4 ? s[g] & 63 : (s[4 + g] & 15) | s[g - 4] >> 6 << 4, m = g < 4 ? s[g + 4] & 63 : s[4 + g] >> 4 | s[g] >> 6 << 4;
    uint32_t c = b[16 + hi * 32 + g / 2 * 32 + j] >> (g % 2 * 4) & 15; if (hi) c |= (b[16 + j] >> g & 1) << 4;
    // `a * b - c * d` der Karte: ein `mad`, also einmal gerundet. Der Bench auf der Karte entscheidet.
    return sycl::half(std::fma(float(c), half_at(b) * float(a), -(half_at(b + 2) * float(m))));
}
static int bad = 0;
template <Fmt F, int B> static void at(const half_t *a, const uint8_t *w, float *o, const uint8_t *t, uint32_t r, uint32_t k, uint32_t n, uint32_t m) { for (uint32_t c = 0; c * 16 < n; ++c) direct<F, B>(a, w, o, t, r, k, n, c, m); }
template <Fmt F> static void check(const char *name, uint32_t n, uint32_t k, const std::vector<uint8_t> &tab, const std::vector<uint8_t> &grid) {
    const uint32_t row = k / UNIT<F> * BYTES<F>;
    std::vector<uint8_t> w(row * n + 256); for (auto &v : w) v = rng();
    auto small = [&](size_t p) { sycl::half h = (int(rng() % 2001) - 1000) * 1e-5f; memcpy(&w[p], &h, 2); };
    if (F == BF) for (size_t i = 0; i + 1 < w.size(); i += 2) { uint16_t h = std::bit_cast<uint32_t>((int(rng() % 20001) - 10000) * (i % 6 ? 1e-5f : 1e-10f)) >> 16; memcpy(&w[i], &h, 2); }
    else for (size_t p = 0; p < row * n; p += BYTES<F>) { small(p + (F == Q6K ? 208 : 0)); if (F == Q5K || F == Q4K) small(p + 2); }
    std::vector<sycl::half> W(n * k); for (uint32_t c = 0; c < n; ++c) for (uint32_t i = 0; i < k; ++i) W[c * k + i] = ref(F, &w[c * row], i, grid.data());
    for (uint32_t r : {1u, 7u, 16u, 23u, 32u, 61u, 100u, 140u}) {
        const uint32_t mt = (r + 7) / 8, kt = k / 16;
        std::vector<sycl::half> x(r * k), a(mt * k * 8, 0); for (auto &v : x) v = (int(rng() % 2001) - 1000) * 1e-3f;
        for (uint32_t m = 0; m < r; ++m) for (uint32_t i = 0; i < k; ++i) a[((m / 8) * kt + i / 16) * 128 + m % 8 * 16 + i % 16] = x[m * k + i];
        std::vector<float> o(r * n + 64, 12345.f);
        for (uint32_t m = 0; m < mt; m += 8) switch (const uint32_t b = mt - m; b > 4 ? 8 : b > 2 ? 4 : b) {
            case 8: at<F, 8>(a.data(), w.data(), o.data(), tab.data(), r, k, n, m); break;
            case 4: at<F, 4>(a.data(), w.data(), o.data(), tab.data(), r, k, n, m); break;
            case 2: at<F, 2>(a.data(), w.data(), o.data(), tab.data(), r, k, n, m); break;
            default: at<F, 1>(a.data(), w.data(), o.data(), tab.data(), r, k, n, m);
        }
        size_t d = 0;
        for (uint32_t m = 0; m < r; ++m) for (uint32_t c = 0; c < n; ++c) { float s = 0; for (uint32_t i = 0; i < k; ++i) s = std::fma(float(x[m * k + i]), float(W[c * k + i]), s); d += std::bit_cast<uint32_t>(s) != std::bit_cast<uint32_t>(o[m * n + c]); }
        for (size_t i = r * n; i < o.size(); ++i) d += o[i] != 12345.f;
        bad += d != 0; printf("%-7s %3u Zeilen %5u -> %-4u ungleich %zu\n", name, r, k, n, d);
    }
}
int main() {
    // Raster von IQ3_S: 512 Einträge zu 4 Beträgen, im Kernel als FP16.
    std::vector<uint8_t> grid(2048), tab(HGRID[S3] + 4096 + 64); for (auto &v : grid) v = 1 + rng() % 64;
    for (int i = 0; i < 2048; ++i) { sycl::half h = grid[i]; memcpy(&tab[HGRID[S3] + 2 * i], &h, 2); }
    check<Q6K>("Q6_K", 40, 1536, tab, grid); check<Q5K>("Q5_K", 36, 1024, tab, grid); check<Q4K>("Q4_K", 36, 1024, tab, grid);
    check<XS4>("IQ4_XS", 20, 1024, tab, grid); check<S3>("IQ3_S", 36, 1024, tab, grid); check<BF>("BF16", 36, 1088, tab, grid); check<BF>("BF16", 48, 320, tab, grid);
    printf("%d Fehler\n", bad); return bad != 0;
}
