/* Prints the number of usable CUDA devices (0 if none or on any error).
 * bwc.pl runs it to decide whether the linear algebra goes to the GPU. */
#include <cstdio>

#include <cuda_runtime.h>

int main()
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        n = 0;
    printf("%d\n", n);
    return 0;
}
