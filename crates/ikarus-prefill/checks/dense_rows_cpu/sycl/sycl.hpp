// Kleine Nachbildung von ESIMD auf der CPU, nur was esimd_dense.hpp und esimd_rows.hpp brauchen.
#pragma once
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <type_traits>
#include <vector>
#define ESIMD_INLINE inline
namespace sycl { using half = _Float16;
struct Grp { std::vector<char> slm; std::barrier<> bar; explicit Grp(int n) : slm(1 << 16), bar(n) {} };
inline thread_local Grp *grp; inline thread_local uint32_t gid, lid;
template <int> struct nd_item { size_t get_group(int) const { return gid; } size_t get_local_id(int) const { return lid; } size_t get_group_range(int) const { return 1; } };
inline thread_local uint32_t gid3[3], range3[3];
template <> struct nd_item<3> { size_t get_group(int d) const { return gid3[d]; } size_t get_group_range(int d) const { return range3[d]; } size_t get_local_id(int) const { return lid; } }; }
