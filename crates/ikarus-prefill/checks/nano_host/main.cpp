// ik_nano_down und ik_nano_down_columns gegen eine Rechnung in FP64: der echte Text von `tile`, mit esimd.hpp auf der CPU.
// Aufruf: main ZEILEN SPALTEN, je Experte 1671168 Bytes: down zeilenweise (Engine) und spaltenweise (by_columns aus ikarus-cpu).
#include "esimd.hpp"
#include "tile.inc"
#include <vector>
constexpr size_t K = 4096, N = 768, B = K * 408;
static std::vector<uint8_t> file(const char *p) { FILE *f = fopen(p, "rb"); CHECK(f); fseek(f, 0, SEEK_END); std::vector<uint8_t> v(ftell(f)); rewind(f); CHECK(fread(v.data(), 1, v.size(), f) == v.size()); fclose(f); return v; }
int main(int, char **a) {
    auto r = file(a[1]), c = file(a[2]); CHECK(r.size() == c.size() && r.size() % B == 0 && !r.empty());
    const float V[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}; double worst[2] = {}; size_t differ = 0; uint32_t seed = 1;
    // Je Experte eine andere Kachelgröße. Vor dem Gewicht liegen 64 Bytes, die Kachel beginnt beim zweiten 8er-Block.
    const unsigned sizes[] = {1, 8, 13, 24, 31, 40, 48, 57, 64};
    for (size_t e = 0; e < r.size() / B && e < 9; ++e) {
        const unsigned rows = sizes[e], blocks = (rows + 7) / 8 + 1;
        std::vector<half_t> mid(blocks * 8 * K, half_t(0)); std::vector<float> x(rows * K);
        for (unsigned t = 0; t < rows; ++t) for (size_t k = 0; k < K; ++k) { seed = seed * 1664525 + 1013904223; float v = seed >> 29 ? 0.f : (seed >> 8 & 0xffff) / 256.f; half_t h = v; x[t * K + k] = h; mid[((t / 8 + 1) * (K / 16) + k / 16) * 128 + t % 8 * 16 + k % 16] = h; }
        std::vector<uint32_t> slot(blocks * 8, ~0u); for (unsigned t = 0; t < rows; ++t) slot[8 + t] = rows - 1 - t;
        uint32_t tile[4] = {1, 1, rows, 0}; std::vector<float> out[2];
        for (int col = 0; col < 2; ++col) {
            uint8_t *pool = (uint8_t *)aligned_alloc(64, B + 192); memset(pool, 0xff, B + 192); memcpy(pool + 128, (col ? c : r).data() + e * B, B); x::lo = pool + 128; x::hi = x::lo + B;
            out[col].assign(rows * N, 1e30f);
            for (unsigned t = 0; t < 24; ++t) { sycl::nd_item<3> it{t, 0}; if (col) Tiles<true, true>::run(it, mid.data(), pool, tile, slot.data(), nullptr, out[col].data(), 64); else Tiles<true>::run(it, mid.data(), pool, tile, slot.data(), nullptr, out[col].data(), 64); }
            free(pool);
        }
        for (unsigned t = 0; t < rows; ++t) {
            double d[2] = {}, n = 0;
            for (size_t i = 0; i < N; ++i) {
                double want = 0;
                for (size_t k = 0; k < K; ++k) { const uint8_t q = r[e * B + i * K / 2 + k / 2] >> k % 2 * 4 & 15; want += (q > 7 ? -1 : 1) * V[q & 7] * std::ldexp(1., r[e * B + N * K / 2 + i * K / 32 + k / 32] - 127) * x[t * K + k]; }
                n += want * want; for (int j = 0; j < 2; ++j) d[j] += std::pow(out[j][(rows - 1 - t) * N + i] - want, 2);
            }
            for (int j = 0; j < 2; ++j) worst[j] = std::fmax(worst[j], std::sqrt(d[j] / n));
        }
        differ += memcmp(out[0].data(), out[1].data(), out[0].size() * 4) != 0;
    }
    printf("Größter Fehler gegen FP64: zeilenweise %.1e, spaltenweise %.1e. Kacheln mit anderen Bits: %zu\n", worst[0], worst[1], differ);
    const bool ok = worst[0] < 1e-5 && worst[1] < 1e-5 && !differ; puts(ok ? "BESTANDEN" : "FEHLER"); return !ok;
}
