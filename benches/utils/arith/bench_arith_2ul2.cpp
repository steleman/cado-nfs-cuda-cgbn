#include "cado.h" // IWYU pragma: keep
#include "arith/modredc_2ul2_default.h" // IWYU pragma: keep
// scan-headers: skip
#define BENCH_ARITH_2UL2
#define BENCH_ARITH_READY_TO_INCLUDE_IMPL_CODE
#include "bench_arith_impl.cpp" // NOLINT(bugprone-suspicious-include)
