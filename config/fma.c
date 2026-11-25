#include <stdlib.h>
#include <x86intrin.h>

int main() {
    volatile __m128 x = _mm_set1_ps(2.0f);
    volatile __m128 y = _mm_set1_ps(12.0f);
    volatile __m128 z = _mm_set1_ps(17.0f);

    z = _mm_fmadd_ps(x, y, z);
    float r = _mm_extract_ps(z, 0);
    return (r == 41.0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
