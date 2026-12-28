#include "tensor_cuda.h"
#include <cuda_runtime.h>

#define TT_MATMUL_TILE_WIDTH 16

static __global__ void tensor_naive_matmul_kernel(const float *a_d, const float *b_d, float *out_d,
                                                  size_t num_rows, size_t num_inner,
                                                  size_t num_cols) {
  size_t row_index = (size_t)blockDim.y * blockIdx.y + threadIdx.y;
  size_t col_index = (size_t)blockDim.x * blockIdx.x + threadIdx.x;

  float accumulator = 0.0f;
  if (row_index < num_rows && col_index < num_cols) {
    for (size_t k = 0; k < num_inner; ++k) {
      accumulator += a_d[row_index * num_inner + k] * b_d[k * num_cols + col_index];
    }
    out_d[row_index * num_cols + col_index] = accumulator;
  }
}

static __global__ void tensor_tiled_matmul_kernel(const float *a_d, const float *b_d, float *out_d,
                                                  size_t num_rows, size_t num_inner,
                                                  size_t num_cols) {
  __shared__ float a_tile[TT_MATMUL_TILE_WIDTH][TT_MATMUL_TILE_WIDTH];
  __shared__ float b_tile[TT_MATMUL_TILE_WIDTH][TT_MATMUL_TILE_WIDTH];

  size_t tx = threadIdx.x;
  size_t ty = threadIdx.y;
  size_t row = (size_t)blockIdx.y * TT_MATMUL_TILE_WIDTH + ty;
  size_t col = (size_t)blockIdx.x * TT_MATMUL_TILE_WIDTH + tx;

  float accumulator = 0.0f;
  size_t num_tiles = (num_inner + TT_MATMUL_TILE_WIDTH - 1) / TT_MATMUL_TILE_WIDTH;

  for (size_t tile = 0; tile < num_tiles; ++tile) {
    size_t a_col = tile * TT_MATMUL_TILE_WIDTH + tx;
    size_t b_row = tile * TT_MATMUL_TILE_WIDTH + ty;

    a_tile[ty][tx] = (row < num_rows && a_col < num_inner) ? a_d[row * num_inner + a_col] : 0.0f;
    b_tile[ty][tx] = (b_row < num_inner && col < num_cols) ? b_d[b_row * num_cols + col] : 0.0f;

    __syncthreads();

    for (size_t k = 0; k < TT_MATMUL_TILE_WIDTH; ++k) {
      accumulator += a_tile[ty][k] * b_tile[k][tx];
    }

    __syncthreads();
  }

  if (row < num_rows && col < num_cols) {
    out_d[row * num_cols + col] = accumulator;
  }
}

static int check_matmul_cuda_op(const tt_tensor *a, const tt_tensor *b, const tt_tensor *out) {
  if (a == nullptr || b == nullptr || out == nullptr || a->data == nullptr || b->data == nullptr ||
      out->data == nullptr || a->ndim != 2 || b->ndim != 2 || out->ndim != 2 ||
      a->shape[1] != b->shape[0] || a->shape[0] != out->shape[0] || b->shape[1] != out->shape[1]) {
    return 1;
  }
  return 0;
}

static int launch_matmul_cuda(const tt_tensor *a, const tt_tensor *b, tt_tensor *out, bool tiled) {
  if (check_matmul_cuda_op(a, b, out) != 0) {
    return 1;
  }

  size_t num_rows = a->shape[0];
  size_t num_cols = b->shape[1];
  size_t num_inner = a->shape[1];
  const size_t tile_width = TT_MATMUL_TILE_WIDTH;

  size_t block_count_x = (num_cols + tile_width - 1) / tile_width;
  size_t block_count_y = (num_rows + tile_width - 1) / tile_width;
  size_t a_bytes = num_rows * num_inner * sizeof(float);
  size_t b_bytes = num_inner * num_cols * sizeof(float);
  size_t out_bytes = num_rows * num_cols * sizeof(float);

  float *a_d = nullptr, *b_d = nullptr, *out_d = nullptr;
  dim3 gridDim((unsigned int)block_count_x, (unsigned int)block_count_y, 1);
  dim3 blockDim((unsigned int)tile_width, (unsigned int)tile_width, 1);
  int status = 1;

  if (cudaMalloc((void **)&a_d, a_bytes) != cudaSuccess ||
      cudaMalloc((void **)&b_d, b_bytes) != cudaSuccess ||
      cudaMalloc((void **)&out_d, out_bytes) != cudaSuccess) {
    goto cleanup;
  }

  if (cudaMemcpy(a_d, a->data, a_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(b_d, b->data, b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    goto cleanup;
  }

  if (tiled) {
    tensor_tiled_matmul_kernel<<<gridDim, blockDim>>>(a_d, b_d, out_d, num_rows, num_inner,
                                                      num_cols);
  } else {
    tensor_naive_matmul_kernel<<<gridDim, blockDim>>>(a_d, b_d, out_d, num_rows, num_inner,
                                                      num_cols);
  }
  if (cudaGetLastError() != cudaSuccess) {
    goto cleanup;
  }

  if (cudaMemcpy(out->data, out_d, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
    goto cleanup;
  }

  status = 0;

cleanup:
  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(out_d);
  return status;
}

int tt_tensor_matmul_cuda(const tt_tensor *a, const tt_tensor *b, tt_tensor *out) {
  return launch_matmul_cuda(a, b, out, false);
}

int tt_tensor_matmul_tiled_cuda(const tt_tensor *a, const tt_tensor *b, tt_tensor *out) {
  return launch_matmul_cuda(a, b, out, true);
}
