// Q8_0-Zeilenkernel für 5, 6, 7, 8 Zeilen, siehe esimd_q8.hpp.
#include "esimd_q8.hpp"
Q8(5)
Q8(6)
Q8(7)
Q8(8)

void ikarus_instantiate_esimd_q8_eight(sycl::queue &q) {
    sycl::nd_range<1> r(1, 1);
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    Q8_GO(5)
    Q8_GO(6)
    Q8_GO(7)
    Q8_GO(8)
}
