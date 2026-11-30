#include "multiply.h"

#include <cuda_runtime.h>
#include <cstdio>

namespace {

constexpr int tile_size = 16;

__global__ void tiled_multiply(const double *a, const double *b, double *c,
                               int rows, int columns)
{
    __shared__ double left[tile_size][tile_size];
    __shared__ double right[tile_size][tile_size];

    int x = threadIdx.x;
    int y = threadIdx.y;
    int row = blockIdx.y * tile_size + y;
    int col = blockIdx.x * tile_size + x;
    double sum = 0.0;

    for (int first = 0; first < columns; first += tile_size) {
        int left_col = first + x;
        int right_row = first + y;
        left[y][x] = row < rows && left_col < columns ? a[row * columns + left_col] : 0.0;
        right[y][x] = right_row < columns && col < columns ? b[right_row * columns + col] : 0.0;
        __syncthreads();

        for (int k = 0; k < tile_size; ++k) sum += left[y][k] * right[k][x];
        __syncthreads();
    }

    if (row < rows && col < columns) c[row * columns + col] = sum;
}

bool check(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA %s failed (%s). Recomputing those rows on the CPU.\n",
                 operation, cudaGetErrorString(status));
    return false;
}

} // namespace

bool cuda_available()
{
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

bool cuda_multiply_rows(const double *a, const double *b, double *c, int rows, int columns)
{
    if (!check(cudaSetDevice(0), "device selection")) return false;

    size_t slab = static_cast<size_t>(rows) * columns;
    size_t square = static_cast<size_t>(columns) * columns;
    double *device_a = nullptr;
    if (!check(cudaMalloc(reinterpret_cast<void **>(&device_a),
                          (2 * slab + square) * sizeof(double)), "allocation"))
        return false;

    double *device_b = device_a + slab;
    double *device_c = device_b + square;
    bool ok = check(cudaMemcpy(device_a, a, slab * sizeof(double), cudaMemcpyHostToDevice), "copy A")
           && check(cudaMemcpy(device_b, b, square * sizeof(double), cudaMemcpyHostToDevice), "copy B");
    if (ok) {
        dim3 grid((columns + tile_size - 1) / tile_size, (rows + tile_size - 1) / tile_size);
        tiled_multiply<<<grid, dim3(tile_size, tile_size)>>>(device_a, device_b, device_c, rows, columns);
        ok = check(cudaGetLastError(), "kernel launch")
          && check(cudaMemcpy(c, device_c, slab * sizeof(double), cudaMemcpyDeviceToHost), "copy C");
    }
    cudaFree(device_a);
    return ok;
}
