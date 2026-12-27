// Rechnet die Zeilenkernel aus kernels/esimd_dense.hpp auf der CPU mit echten Gewichten: qwen4.py schreibt Gewichte und Eingaben und
// vergleicht. Prüft hier, dass jede Zeile neben 1 bis 7 anderen bitgleich zum Einzellauf ist.
// Aufruf: qwen4 FORMAT FORM n k gewichte eingaben ausgaben
#include "esimd_dense.hpp"
#include <cstdio>
#include <string>
#include <thread>
static void run(uint32_t groups, const std::function<void(sycl::nd_item<1>)> &f) {
    std::vector<std::jthread> th;
    for (uint32_t a = 0; a < 3; ++a) th.emplace_back([&, a] {
        sycl::Grp g(1); sycl::grp = &g; sycl::lid = 0;
        for (uint32_t i = a; i < groups; i += 3) { sycl::gid = i; f({}); }
    });
}
static std::vector<char> load(const char *p, size_t extra) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); size_t n = ftell(f); rewind(f);
    std::vector<char> b(n + extra); if (fread(b.data(), 1, n, f) != n) abort(); fclose(f); return b;
}
template <class F> void rows(int t, F f) {
    [&]<int... I>(std::integer_sequence<int, I...>) { ((t == I + 1 ? f(std::integral_constant<int, I + 1>{}) : void()), ...); }(std::make_integer_sequence<int, 8>{});
}
int main(int, char **v) {
    const std::string ty = v[1], form = v[2];
    const uint32_t n = atoi(v[3]), k = atoi(v[4]);
    auto wb = load(v[5], 256), xb = load(v[6], 64);
    const uint8_t *w = (const uint8_t *)wb.data(); const float *x = (const float *)xb.data();
    std::vector<uint8_t> tab(33920);
    auto calc = [&](int t, const float *a, float *o) {
        rows(t, [&](auto c) {
            constexpr int T = decltype(c)::value;
            auto q = [&]<Fmt F>() {
                if (form == "wave") { const uint32_t s = (n + (n + 2047) / 2048 * 2 - 1) / ((n + 2047) / 2048 * 2); run(s, [&](auto it) { wave<F, T>(it, w, a, o, tab.data(), n, k); }); }
                else run(n, [&](auto it) { dense<F, T, 1>(it, w, a, o, tab.data(), n, k); });
            };
            if (ty == "Q6_K") q.template operator()<Q6K>(); else if (ty == "Q5_K") q.template operator()<Q5K>();
            else if (ty == "Q4_K") q.template operator()<Q4K>(); else if (ty == "IQ4_XS") q.template operator()<XS4>();
            else if (form == "four") run(n / 4, [&](auto it) { dense_bf16<T, 4>(it, (const uint16_t *)w, a, o, n, k); });
            else run(n, [&](auto it) { dense_bf16<T, 1>(it, (const uint16_t *)w, a, o, n, k); });
        });
    };
    std::vector<float> one(8ull * n), many(8ull * n);
    for (int t = 0; t < 8; ++t) calc(1, x + (size_t)t * k, one.data() + (size_t)t * n);
    size_t bad = 0;
    for (int t = 2; t <= 8; ++t) {
        std::fill(many.begin(), many.end(), 12345.678f); calc(t, x, many.data());
        for (size_t i = 0; i < many.size(); ++i) bad += std::bit_cast<uint32_t>(many[i]) != std::bit_cast<uint32_t>(i < (size_t)t * n ? one[i] : 12345.678f);
    }
    FILE *f = fopen(v[7], "wb"); fwrite(one.data(), 4, one.size(), f); fclose(f);
    printf("%zu\n", bad);
}
