#include "cado.h" // IWYU pragma: keep
#include "arith/modredc_ul_default.h" // IWYU pragma: keep
// scan-headers: skip
#define BENCH_ARITH_UL
#define BENCH_ARITH_READY_TO_INCLUDE_IMPL_CODE
#include "bench_arith_impl.cpp" // NOLINT(bugprone-suspicious-include)
