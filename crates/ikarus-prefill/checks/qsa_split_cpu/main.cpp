// Rechnet die Decode-Attention aus kernels/esimd_qsa_rows.cpp auf der CPU, ohne Karte, samt Zusammenfassen der Teile wie
// `prefill_pool_decode_reduce_fast`. Referenz: FP64 auf den gleichen Eingaben, daneben der heutige Rechenweg in FP32 (Token für Token,
// 16 Teile). Geprüft: Abweichung, jede Zeile allein, im Fenster und im Stapel bitgleich, NaN bei falschem Status und falscher
// Gruppenzahl. Zufallsdaten, Positionen um jede Grenze (Rest der Gruppe, 512 Gruppen). Aufruf: ./run.sh
#define CHECK_ON_CPU
#include "esimd_qsa_rows.cpp"
#include <cstdio>
#include <random>
#include <set>
static std::mt19937_64 rng(5);
static float uni(float a) { return (float(rng() % 2000001) / 1e6f - 1.f) * a; }
static int bad = 0;
struct Data { int Q; uint32_t pos0, rows; std::vector<float> qg; std::vector<uint8_t> kv; std::vector<uint32_t> groups, counts, status; };
static uint16_t f32_to_f16(float x) { sycl::half h(x); uint16_t u; memcpy(&u, &h, 2); return u; }
static float f16_to_f32(uint16_t u) { sycl::half h; memcpy(&h, &u, 2); return float(h); }
template <class T> static void fwht256_vec(T *v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                T a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= T(0.0625);
}
static Data data(int Q, uint32_t pos0, uint32_t rows, float amp) {
    Data d{Q, pos0, rows, {}, {}, {}, {}, {}};
    d.qg.resize(size_t(rows) * Q * 512); for (auto &v : d.qg) v = uni(amp);
    d.kv.resize(size_t(pos0 + rows) * KV);
    for (size_t t = 0; t < pos0 + rows; ++t) {
        for (int i = 0; i < 512; ++i) d.kv[t * KV + i] = rng();
        uint16_t s[4]; for (int i = 0; i < 4; ++i) s[i] = f32_to_f16(0.07f + uni(0.02f)); memcpy(&d.kv[t * KV + 512], s, 8);
    }
    d.status.assign(pos0 + rows, 0); d.groups.assign(size_t(rows) * TOP, 0xdead); d.counts.resize(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t full = (pos0 + r + 1) / 4, n = std::min(full, TOP); d.counts[r] = n;
        std::set<uint32_t> s; if (full <= TOP) for (uint32_t i = 0; i < full; ++i) s.insert(i); else while (s.size() < TOP) s.insert(rng() % full);
        std::copy(s.begin(), s.end(), d.groups.begin() + size_t(r) * TOP);
    }
    return d;
}
static int nib(uint8_t b, int hi) { int c = hi ? b >> 4 : b & 15; return (c ^ 8) - 8; }
// Eine Zeile, ein Kopf. T = double: Referenz. T = float: heutiger Weg, `parts` Teile zu je ganzen Gruppen.
template <class T> void ref(const Data &d, uint32_t r, int h, uint32_t parts, T *out) {
    const uint32_t pos = d.pos0 + r + 1, full = pos / 4, n = d.counts[r]; const int kvh = h / (d.Q / 2);
    const float *q = &d.qg[(size_t(r) * d.Q + h) * 512];
    std::vector<uint32_t> tok; for (uint32_t i = 0; i < n; ++i) for (int j = 0; j < 4; ++j) tok.push_back(d.groups[size_t(r) * TOP + i] * 4 + j);
    const uint32_t per = (n + parts - 1) / parts * 4;
    for (uint32_t t = full * 4; t < pos; ++t) tok.push_back(t);
    T M = -INFINITY, S = 0, A[256] = {};
    for (uint32_t p = 0; p < parts; ++p) {
        T m = -INFINITY, s = 0, a[256] = {};
        for (uint32_t i = p * per; i < tok.size() && (i < (p + 1) * per || p == parts - 1); ++i) {
            const uint8_t *k = &d.kv[size_t(tok[i]) * KV]; uint16_t su[4]; memcpy(su, k + 512, 8); float sc[4]; for (int j = 0; j < 4; ++j) sc[j] = f16_to_f32(su[j]);
            T x = 0; for (int c = 0; c < 256; ++c) x += T(q[c]) * T(nib(k[128 * kvh + c / 2], c % 2));
            x *= T(sc[kvh]) / 16; const T nx = std::max(m, x), old = std::exp(m - nx), w = std::exp(x - nx); s = s * old + w; m = nx;
            for (int c = 0; c < 256; ++c) a[c] = a[c] * old + w * T(sc[2 + kvh]) * T(nib(k[256 + 128 * kvh + c / 2], c % 2));
        }
        if (s == 0) continue;
        const T nx = std::max(M, m), old = S == 0 ? T(0) : std::exp(M - nx), cur = std::exp(m - nx); S = S * old + s * cur; M = nx;
        for (int c = 0; c < 256; ++c) A[c] = A[c] * old + a[c] * cur;
    }
    fwht256_vec(A);
    for (int c = 0; c < 256; ++c) out[c] = A[c] / S / (1 + std::exp(-T(q[256 + c])));
}
static void reduce(const std::vector<float> &part, const float *qg, std::vector<float> &out, int Q, uint32_t parts) {
    for (size_t i = 0; i < out.size() / 256; ++i) {
        float M = -INFINITY, S = 0, A[256] = {};
        for (uint32_t s = 0; s < parts; ++s) {
            const float *p = &part[(i * parts + s) * 258];
            if (std::isnan(p[1])) { S = NAN; break; } if (p[1] == 0) continue;
            const float nx = std::max(M, p[0]), old = S == 0 ? 0 : std::exp(M - nx), cur = std::exp(p[0] - nx); S = S * old + p[1] * cur; M = nx;
            for (int c = 0; c < 256; ++c) A[c] = A[c] * old + p[2 + c] * cur;
        }
        fwht256_vec(A);
        for (int c = 0; c < 256; ++c) out[i * 256 + c] = A[c] / S / (1 + std::exp(-qg[i * 512 + 256 + c]));
    }
}
// Startgitter wie xmx.rs: (Teile, Zeilen, Q / N), danach das Zusammenfassen.
template <int N, int Q> std::vector<float> kernel(const Data &d, uint32_t r0, uint32_t rows, bool slots, uint32_t parts = 32) {
    std::vector<float> part(size_t(rows) * Q * parts * 258, 777.f), out(size_t(rows) * Q * 256);
    std::vector<uint64_t> h(rows, uint64_t(d.kv.data())), st(rows, uint64_t(d.status.data())); std::vector<uint32_t> f(rows); for (uint32_t r = 0; r < rows; ++r) f[r] = d.pos0 + r0 + r;
    const float *qg = &d.qg[size_t(r0) * Q * 512]; const uint32_t *g = &d.groups[size_t(r0) * TOP], *c = &d.counts[r0];
    split_rows<N, Q> a{qg, d.kv.data(), part.data(), g, c, d.status.data(), d.pos0 + r0}; split_slots<N, Q> b{qg, h.data(), part.data(), g, c, st.data(), f.data()};
    sycl::range3[0] = Q / N; sycl::range3[1] = rows; sycl::range3[2] = parts;
    for (uint32_t p = 0; p < Q / N; ++p) for (uint32_t r = 0; r < rows; ++r) for (uint32_t s = 0; s < parts; ++s) { sycl::gid3[0] = p; sycl::gid3[1] = r; sycl::gid3[2] = s; if (slots) b({}); else a({}); }
    reduce(part, qg, out, Q, parts);
    return out;
}
struct Err { double sum = 0, size = 0, most = 0; void add(double a, double b) { const double e = std::isfinite(a) ? std::abs(a - b) : INFINITY; sum += e * e; size += b * b; most = std::max(most, e); } double rel() const { return std::sqrt(sum / size); } };
template <int N, int Q> void check(uint32_t pos0, float amp) {
    const uint32_t rows = 8; Data d = data(Q, pos0, rows, amp); const size_t w = size_t(Q) * 256;
    std::vector<float> one; for (uint32_t r = 0; r < rows; ++r) { auto o = kernel<N, Q>(d, r, 1, false); one.insert(one.end(), o.begin(), o.end()); }
    Err neu, alt; std::vector<double> x(256); std::vector<float> y(256);
    for (uint32_t r = 0; r < rows; ++r) for (int h = 0; h < Q; ++h) { ref<double>(d, r, h, 1, x.data()); ref<float>(d, r, h, 16, y.data()); for (int c = 0; c < 256; ++c) { neu.add(one[r * w + h * 256 + c], x[c]); alt.add(y[c], x[c]); } }
    int diff = 0;
    for (bool s : {false, true}) for (uint32_t t : {2u, 5u, 8u}) for (uint32_t r = 0; r + t <= rows; r += t) { auto o = kernel<N, Q>(d, r, t, s); diff += memcmp(o.data(), &one[r * w], o.size() * 4) != 0; }
    { auto o = kernel<N, Q>(d, 0, 1, true); diff += memcmp(o.data(), one.data(), o.size() * 4) != 0; }
    // Fehler in den Daten müssen als NaN ankommen.
    int nan = 0; const uint32_t last = pos0 / 4 ? d.groups[0] * 4 : pos0;
    d.status[last] = 1; for (float v : kernel<N, Q>(d, 0, 1, false)) nan += !std::isnan(v); d.status[last] = 0;
    d.counts[0] += 1; for (float v : kernel<N, Q>(d, 0, 1, false)) nan += !std::isnan(v);
    const bool ok = neu.rel() < 1e-3 && !diff && !nan; bad += !ok;
    printf("%d von %d Köpfen, ab Position %5u, Q bis %.2f: neu %.1e (größte %.1e), heute FP32 %.1e, ungleich %d, ohne NaN %d%s\n", N, Q, pos0, amp, neu.rel(), neu.most, alt.rel(), diff, nan, ok ? "" : "  FEHLER");
}
// Neun Folgen mit eigener KV, eigenem Status und eigener Position im selben Stapel, gegen jede Folge allein. Ist ein Status falsch,
// darf nur diese Zeile NaN werden. Fall von opus-ikarus-review.
template <int N, int Q> void mixed() {
    constexpr uint32_t parts = 32; const size_t w = size_t(Q) * 256;
    std::vector<Data> d; for (uint32_t p : {2047u, 0u, 6000u, 1u, 2u, 3u, 14u, 1003u, 2050u}) d.push_back(data(Q, p, 1, 0.75f));
    auto run = [&] {
        std::vector<float> qg; std::vector<uint32_t> g, c, f; std::vector<uint64_t> h, st;
        for (auto &x : d) { qg.insert(qg.end(), x.qg.begin(), x.qg.end()); g.insert(g.end(), x.groups.begin(), x.groups.end()); c.push_back(x.counts[0]); f.push_back(x.pos0); h.push_back(uint64_t(x.kv.data())); st.push_back(uint64_t(x.status.data())); }
        std::vector<float> part(d.size() * Q * parts * 258, 777.f), out(d.size() * w);
        split_slots<N, Q> k{qg.data(), h.data(), part.data(), g.data(), c.data(), st.data(), f.data()};
        sycl::range3[0] = Q / N; sycl::range3[1] = d.size(); sycl::range3[2] = parts;
        for (uint32_t p = 0; p < Q / N; ++p) for (uint32_t r = 0; r < d.size(); ++r) for (uint32_t s = 0; s < parts; ++s) { sycl::gid3[0] = p; sycl::gid3[1] = r; sycl::gid3[2] = s; k({}); }
        reduce(part, qg.data(), out, Q, parts); return out;
    };
    auto o = run(); int diff = 0, wrong = 0;
    for (size_t r = 0; r < d.size(); ++r) { auto a = kernel<N, Q>(d[r], 0, 1, false); diff += memcmp(a.data(), &o[r * w], w * 4) != 0; }
    d[2].status[d[2].groups[0] * 4] = 1; o = run();
    for (size_t r = 0; r < d.size(); ++r) { size_t n = 0; for (size_t i = 0; i < w; ++i) n += std::isnan(o[r * w + i]); wrong += n != (r == 2 ? w : 0); }
    bad += diff || wrong; printf("%d von %d Köpfen, %zu verschiedene Folgen im Stapel: %d anders als allein, %d mit falschem NaN\n", N, Q, d.size(), diff, wrong);
}
template <int N, int Q> void all() { mixed<N, Q>(); for (uint32_t p : {0u, 13u, 1000u, 2041u, 2047u, 6000u}) check<N, Q>(p, 0.75f); check<N, Q>(6000, 4.f); }
int main(int, char **a) { switch (*a[1]) { case '4': all<4, 16>(); break; default: all<6, 24>(); } printf("%d Fehler\n", bad); return bad != 0; }
