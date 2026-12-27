// Q8_0-Zeilenkernel für 1, 2, 3, 4 Zeilen, siehe esimd_q8.hpp.
#include "esimd_q8.hpp"
Q8(1)
Q8(2)
Q8(3)
Q8(4)

void ikarus_instantiate_esimd_q8_rows(sycl::queue &q) {
    sycl::nd_range<1> r(1, 1);
#define GO(T) q.submit([&](sycl::handler &h) { h.parallel_for<T>(r, T{}); });
    Q8_GO(1)
    Q8_GO(2)
    Q8_GO(3)
    Q8_GO(4)
}
