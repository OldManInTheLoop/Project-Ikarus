// Prüft esimd_index.cpp ohne Karte: gleiche 512 Gruppen in gleicher Reihenfolge wie `index_topk_wg256` oder der Vermerk REDO. Nach dem
// Rückweg stimmt jede Zeile, auch ungültige.
// Die Scores der Referenz rechnet diese Datei selbst, die Auswahl macht der echte Kernel aus topk.cl auf dem Prozessor (OpenCL)
// und zur Kontrolle eine einfache Sortierung.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>
namespace sycl::ext::intel::esimd {
#define CMP(o) template <class A, class B> requires (is_v<A>::value || is_v<B>::value) auto operator o(const A &a, const B &b) { \
    constexpr int N = len<A, B>(); simd<uint16_t, N> r; for (int i = 0; i < N; ++i) r.v[i] = at(a, i) o at(b, i); return r; }
CMP(<) CMP(>) CMP(==)
#undef CMP
template <int N> uint32_t pack_mask(const simd<uint16_t, N> &m) { uint32_t r = 0; for (int i = 0; i < N; ++i) r |= uint32_t(m[i] != 0) << i; return r; }
inline uint32_t cbit(uint32_t v) { return std::popcount(v); }
}
namespace sycl::ext::intel::experimental::esimd {
template <class T, int N, lsc_data_size, cache_hint, cache_hint> void lsc_block_store(T *p, const es::simd<T, N> &s) { memcpy(p, s.v, sizeof s.v); }
template <class T, int E, lsc_data_size, cache_hint, cache_hint, int L, class O> void lsc_scatter(T *p, const es::simd<O, L> &at, const es::simd<T, E * L> &v, const es::simd<uint16_t, L> &on = es::simd<uint16_t, L>(uint16_t(1))) {
    for (int e = 0; e < E; ++e) for (int l = 0; l < L; ++l) if (on[l]) memcpy((char *)p + at[l] + e * sizeof(T), &v[e * L + l], sizeof(T));
}
}
#define CHECK_ON_CPU
#include "esimd_index.cpp"
using V = std::vector<uint32_t>;
static std::atomic<int> bad_total;
template <class F> static void par(uint32_t n, F f) {
    std::atomic<uint32_t> next{0}; std::vector<std::thread> t;
    for (int i = 0; i < 6; ++i) t.emplace_back([&] { sycl::Grp g(1); sycl::grp = &g; for (uint32_t k; (k = next++) < n;) { memset(g.slm.data(), 0x5a, g.slm.size()); f(k); } });
    for (auto &x : t) x.join();
}
static void at(uint32_t x, uint32_t y = 0) { sycl::gid3[2] = x; sycl::gid3[1] = y; sycl::gid3[0] = 0; }

struct Cl {
    cl_context c; cl_command_queue q; cl_kernel k;
    Cl() {
        cl_platform_id p[8]; cl_uint n; clGetPlatformIDs(8, p, &n); cl_device_id d = 0;
        for (cl_uint i = 0; i < n && !d; ++i) if (clGetDeviceIDs(p[i], CL_DEVICE_TYPE_CPU, 1, &d, 0)) d = 0;   // nur der Prozessor, nie die Karte
        if (!d) { puts("kein OpenCL für den Prozessor"); exit(2); }
        cl_int e; c = clCreateContext(0, 1, &d, 0, 0, &e); q = clCreateCommandQueueWithProperties(c, d, 0, &e);
        std::ifstream f("../../kernels/topk.cl"); std::stringstream s; s << f.rdbuf(); std::string t = s.str();
        // Nur dieser Kernel, unverändert: An den übrigen stürzt der Übersetzer für den Prozessor ab.
        const size_t i0 = t.find("inline uint topk_ordered_key"), i1 = t.find("__kernel void index_topk_wg256("), i2 = t.find("\n}\n", i1); t = t.substr(i0, i2 + 3 - i0); const char *z = t.c_str();
        cl_program g = clCreateProgramWithSource(c, 1, &z, 0, &e);
        if (clBuildProgram(g, 1, &d, "-cl-std=CL3.0", 0, 0)) { std::vector<char> l(1 << 16); clGetProgramBuildInfo(g, d, CL_PROGRAM_BUILD_LOG, l.size(), l.data(), 0); printf("%.3000s\n", l.data()); exit(2); }
        k = clCreateKernel(g, "index_topk_wg256", &e); if (e) { printf("Kernel %d\n", e); exit(2); }
        puts("Referenz bereit"); fflush(stdout);
    }
    void run(const std::vector<float> &s, uint32_t first, uint32_t rows, uint32_t stride, V &ids, V &counts, cl_uint redo = 0) {
        cl_int e; cl_mem a = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, s.size() * 4, (void *)s.data(), &e), b = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, ids.size() * 4, ids.data(), &e), m = clCreateBuffer(c, CL_MEM_COPY_HOST_PTR, counts.size() * 4, counts.data(), &e);
        clSetKernelArg(k, 0, 8, &a); clSetKernelArg(k, 1, 8, &b); clSetKernelArg(k, 2, 8, &m); clSetKernelArg(k, 3, 4, &first); clSetKernelArg(k, 4, 4, &stride); clSetKernelArg(k, 5, 4, &redo);
        size_t gl = rows * 256ul, lo = 256; if ((e = clEnqueueNDRangeKernel(q, k, 1, 0, &gl, &lo, 0, 0, 0))) { printf("Start %d\n", e); exit(2); }
        clEnqueueReadBuffer(q, b, 1, 0, ids.size() * 4, ids.data(), 0, 0, 0); clEnqueueReadBuffer(q, m, 1, 0, counts.size() * 4, counts.data(), 0, 0, 0);
        clReleaseMemObject(a); clReleaseMemObject(b); clReleaseMemObject(m);
    }
};

struct Case { uint32_t first, rows; std::vector<sycl::half> keys; std::vector<float> q; };
static Case blank(uint32_t first, uint32_t rows) { return {first, rows, std::vector<sycl::half>(((first + rows) / 4 + 15) / 16 * 2048ul), std::vector<float>(rows * 512ul)}; }
// expect: 0 = kein REDO erlaubt, 1 = REDO erlaubt, 2 = REDO überall verlangt, 3 = in jeder zweiten Zeile
static void test(Cl &cl, const char *name, const Case &c, int expect, uint32_t want = 1100, uint32_t room = 0) {
    const uint32_t stride = ((c.first + c.rows) / 4 + 15) & ~15u, tiles = stride / 16, spans = (tiles + SPAN - 1) / SPAN;
    if (!room) room = (std::min(MOST, (spans > 8 ? 16384 : 8192) / spans) & ~31u) - 1;   // 64 MiB wie der heutige Score-Puffer: 1024 Zeilen, über 128K 512
    std::vector<float> s(size_t(c.rows) * stride, -INFINITY);
    par(c.rows, [&](uint32_t r) {
        std::vector<float> h(512); for (int i = 0; i < 512; ++i) h[i] = float(sycl::half(c.q[r * 512ul + i]));
        for (uint32_t g = 0; g < (c.first + r + 1) / 4; ++g) {
            float t = 0; const sycl::half *k = &c.keys[g / 16 * 2048ul + g % 16];
            for (int j = 0; j < 4; ++j) { float a = 0; for (int d = 0; d < 128; ++d) a = std::fma(h[j * 128 + d], float(k[d * 16]), a); const float m = std::isfinite(a) ? std::fmax(a, 0.f) : NAN; t = j ? t + m : m; }
            s[r * (size_t)stride + g] = t;
        }
    });
    V ri(c.rows * 512ul, 7), rc(c.rows, 7); cl.run(s, c.first, c.rows, stride, ri, rc);
    std::vector<sycl::half> smp(c.rows * 2048ul); std::vector<float> bound(c.rows);
    V part(c.rows * (size_t)spans * (room + 1) * 2, 0x5a5a5a5a), ids(c.rows * 512ul, 7), counts(c.rows, 7);
    par(c.rows / 8, [&](uint32_t b) { at(b); index_sample{c.keys.data(), c.q.data(), smp.data(), c.first}({}); });
    par(c.rows, [&](uint32_t r) { at(r); index_bound{smp.data(), bound.data(), c.first, want}({}); });
    par(c.rows / 8 * spans, [&](uint32_t i) { at(i % (c.rows / 8), i / (c.rows / 8)); index_filter{c.keys.data(), c.q.data(), bound.data(), part.data(), c.first, spans, room}({}); });
    par(c.rows, [&](uint32_t r) { at(r); index_select{part.data(), ids.data(), counts.data(), spans, room}({}); });
    // Rückweg: Zeilen ohne REDO bleiben, wie sie sind, auch in den Scores.
    V fi = ids, fc = counts; std::vector<float> back(c.rows * (size_t)stride, 1e30f);
    par(c.rows / 8 * spans, [&](uint32_t i) { at(i % (c.rows / 8), i / (c.rows / 8)); index_redo{c.keys.data(), c.q.data(), counts.data(), back.data(), c.first, stride}({}); });
    cl.run(back, c.first, c.rows, stride, fi, fc, 1);
    uint32_t end = 0; for (uint32_t r = 0; r < c.rows; ++r) {
        end += fc[r] != rc[r] || (rc[r] <= 512 && memcmp(&fi[r * 512ul], &ri[r * 512ul], rc[r] * 4ul));
        if (counts[r] != REDO) end += std::any_of(&back[r * (size_t)stride], &back[r * (size_t)stride] + stride, [](float f) { return f != 1e30f; }) || memcmp(&fi[r * 512ul], &ids[r * 512ul], 2048);
        else end += (c.first + r + 1) / 4 > 512 && memcmp(&back[r * (size_t)stride], &s[r * (size_t)stride], (c.first + r + 1) / 4 * 4ul) && rc[r] == 512;
    }
    uint32_t redo = 0, wrong = 0, ref = 0, lo = ~0u, hi = 0;
    for (uint32_t r = 0; r < c.rows; ++r) {
        const float *v = &s[r * (size_t)stride]; const uint32_t n = (c.first + r + 1) / 4;
        const bool fin = std::all_of(v, v + n, [](float f) { return std::isfinite(f); });
        if (fin && n > 512) {   // Kontrolle der Referenz
            V o(n); for (uint32_t i = 0; i < n; ++i) o[i] = i;
            std::partial_sort(o.begin(), o.begin() + 512, o.end(), [&](uint32_t a, uint32_t b) { return v[a] != v[b] ? v[a] > v[b] : a < b; }); std::sort(o.begin(), o.begin() + 512);
            ref += rc[r] != 512 || memcmp(o.data(), &ri[r * 512ul], 2048);
        }
        uint32_t m = 0; for (uint32_t i = 0; i < n; ++i) m += v[i] >= bound[r]; lo = std::min(lo, m); hi = std::max(hi, m);
        if (counts[r] == REDO) { ++redo; continue; }
        wrong += counts[r] != rc[r] || memcmp(&ids[r * 512ul], &ri[r * 512ul], 2048);
    }
    const bool f = wrong || ref || end || (expect == 0 && redo) || (expect == 2 && redo != c.rows) || (expect == 3 && redo != c.rows / 2); bad_total += f;
    printf("%-46s ab %6u, %3u Zeilen: %u falsch, %u REDO, danach %u falsch, Kandidaten %u bis %u%s%s\n", name, c.first, c.rows, wrong, redo, end, lo, hi, ref ? ", REFERENZ UNEINIG" : "", f ? "  FEHLER" : "");
}

// Themen, die über einige Gruppen anhalten: Nachbarn im Text haben ähnliche Schlüssel.
static Case text(uint32_t first, uint32_t rows, uint32_t seed, int hold) {
    std::mt19937 g(seed); std::normal_distribution<float> n; Case c = blank(first, rows); std::vector<float> topic(64 * 128); for (auto &x : topic) x = n(g);
    auto unit = [](float *p) { float s = 0; for (int i = 0; i < 128; ++i) s += p[i] * p[i]; s = 1 / std::sqrt(s); for (int i = 0; i < 128; ++i) p[i] *= s * 4; };
    int t = 0; float k[128];
    for (uint32_t i = 0; i < c.keys.size() / 128; ++i) { if (g() % hold == 0) t = g() % 64; for (int d = 0; d < 128; ++d) k[d] = topic[t * 128 + d] * 0.7f + n(g); unit(k); for (int d = 0; d < 128; ++d) c.keys[i / 16 * 2048ul + d * 16 + i % 16] = k[d]; }
    for (uint32_t r = 0; r < rows * 4; ++r) { t = g() % 64; for (int d = 0; d < 128; ++d) k[d] = topic[t * 128 + d] * 0.7f + n(g); unit(k); memcpy(&c.q[r * 128ul], k, 512); }
    return c;
}
// Jede Gruppe bekommt genau den gewünschten Score: Query-Kopf 0 ist der erste Einheitsvektor.
template <class F> static Case shape(uint32_t first, uint32_t rows, F f) {
    Case c = blank(first, rows); for (uint32_t r = 0; r < rows; ++r) c.q[r * 512ul] = 1;
    for (uint32_t i = 0; i < c.keys.size() / 128; ++i) c.keys[i / 16 * 2048ul + i % 16] = sycl::half(f(i));
    return c;
}
int main() {
    Cl cl; std::mt19937 g(5); std::uniform_real_distribution<float> u(0.01f, 8.f);
    for (uint32_t first : {16384u, 32765u, 65536u, 131071u}) test(cl, "Text, Themen über 40 Gruppen", text(first, 16, first, 40), 1);
    test(cl, "Text, Themen über 400 Gruppen", text(100001, 16, 3, 400), 1);
    test(cl, "Text, volle 256K", text(262144 - 16, 16, 4, 40), 1);
    test(cl, "zufällige Scores", shape(262144 - 16, 16, [&](uint32_t) { return u(g); }), 0);
    test(cl, "nur 50 verschiedene Werte", shape(60001, 16, [&](uint32_t) { return float(g() % 50); }), 1);
    test(cl, "Gleichstand an der Grenze", shape(60001, 16, [&](uint32_t i) { return i % 100 == 7 ? 5.f : i % 16 == 3 ? 4.f : u(g) / 8; }), 0);
    test(cl, "steigend, beste am Ende", shape(60001, 16, [&](uint32_t i) { return 1 + i / 16384.f; }), 1);
    test(cl, "alle gleich", shape(60001, 16, [&](uint32_t) { return 2.f; }), 2);
    test(cl, "alle null", shape(60001, 16, [&](uint32_t) { return -1.f; }), 2);
    test(cl, "ein NaN in Gruppe 77", shape(60001, 16, [&](uint32_t i) { return i == 77 ? NAN : u(g); }), 2);
    test(cl, "NaN hinter dem Ende stört nicht", [&] { Case c = shape(60001, 16, [&](uint32_t i) { return i > (60001 + 16) / 4 - 1 ? NAN : u(g); }); return c; }(), 0);
    test(cl, "unendlich in Gruppe 9000", shape(60001, 16, [&](uint32_t i) { return i == 9000 ? INFINITY : u(g); }), 2);
    test(cl, "zu wenig Platz je Abschnitt", shape(262128, 16, [&](uint32_t) { return u(g); }), 2, 1100, 63);
    test(cl, "Platz nicht durch 32 teilbar", shape(262128, 16, [&](uint32_t) { return u(g); }), 2, 1100, 1000);
    test(cl, "zusammen zu viele Kandidaten", shape(262128, 16, [&](uint32_t) { return u(g); }), 2, 3000);
    // Fund von Codex: Volle letzte Abschnitte, der letzte Ladebefehl darf nicht hinter den Puffer greifen.
    for (uint32_t n : {1983u, 1984u}) test(cl, "fast alle Plätze belegt", shape(16368, 16, [&](uint32_t i) { return i < n ? 2.f : 1.f; }), n == 1984);
    test(cl, "neun Abschnitte, letzter voll", shape(147440, 16, [&](uint32_t i) { return i >= 36860 - 1700 ? 2.f : 1.f; }), 0);
    // Gemischt: In jeder zweiten Zeile sind alle Scores gleich.
    test(cl, "jede zweite Zeile REDO", [&] { Case c = shape(60001, 16, [&](uint32_t) { return u(g); }); for (uint32_t i = 0; i < c.keys.size() / 128; ++i) c.keys[i / 16 * 2048ul + 128 * 16 / 128 + i % 16] = 2.f; for (uint32_t r = 0; r < 16; r += 2) { c.q[r * 512ul] = 0; c.q[r * 512ul + 1] = 1; } return c; }(), 3);
    test(cl, "höchstens 512 Gruppen", shape(2000, 16, [&](uint32_t) { return u(g); }), 2);
    test(cl, "knapp über 512 Gruppen", shape(2064, 16, [&](uint32_t) { return u(g); }), 1);
    printf("%d Fehler\n", (int)bad_total); return bad_total != 0;
}
