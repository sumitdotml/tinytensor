#include "tensor.h"
#include "tensor_cuda.h"
#include <math.h>
#include <stdio.h>

static int check_close(const char *label, const tt_tensor *actual, const tt_tensor *expected,
                       float tol) {
  for (size_t i = 0; i < expected->numel; ++i) {
    float diff = fabsf(actual->data[i] - expected->data[i]);
    if (diff > tol) {
      fprintf(stderr, "%s[%zu]: expected %f, got %f (diff %f)\n", label, i, expected->data[i],
              actual->data[i], diff);
      return 1;
    }
  }
  return 0;
}

static int run_small_case(void) {
  tt_tensor a = {};
  tt_tensor b = {};
  tt_tensor naive = {};
  tt_tensor tiled = {};
  const size_t a_shape[] = {2, 3};
  const size_t b_shape[] = {3, 4};
  const size_t out_shape[] = {2, 4};
  const float expected[] = {38.0f, 44.0f, 50.0f, 56.0f, 83.0f, 98.0f, 113.0f, 128.0f};
  int status = 1;

  if (tt_tensor_create(&a, 2, a_shape) != 0 || tt_tensor_create(&b, 2, b_shape) != 0 ||
      tt_tensor_create(&naive, 2, out_shape) != 0 || tt_tensor_create(&tiled, 2, out_shape) != 0) {
    fprintf(stderr, "failed to create tensors for small CUDA matmul test\n");
    goto cleanup;
  }

  for (size_t i = 0; i < a.numel; ++i) {
    a.data[i] = (float)(i + 1);
  }
  for (size_t i = 0; i < b.numel; ++i) {
    b.data[i] = (float)(i + 1);
  }

  if (tt_tensor_matmul_cuda(&a, &b, &naive) != 0 ||
      tt_tensor_matmul_tiled_cuda(&a, &b, &tiled) != 0) {
    fprintf(stderr, "small CUDA matmul call failed\n");
    goto cleanup;
  }

  for (size_t i = 0; i < naive.numel; ++i) {
    if (naive.data[i] != expected[i] || tiled.data[i] != expected[i]) {
      fprintf(stderr, "small[%zu]: expected %f, naive=%f, tiled=%f\n", i, expected[i],
              naive.data[i], tiled.data[i]);
      goto cleanup;
    }
  }

  if (tt_tensor_matmul_cuda(&a, &naive, &naive) == 0 ||
      tt_tensor_matmul_tiled_cuda(&a, &tiled, &tiled) == 0) {
    fprintf(stderr, "CUDA matmul accepted incompatible inner dimensions\n");
    goto cleanup;
  }

  if (tt_tensor_matmul_cuda(&a, &b, &a) == 0 || tt_tensor_matmul_tiled_cuda(&a, &b, &a) == 0) {
    fprintf(stderr, "CUDA matmul accepted an incorrect output shape\n");
    goto cleanup;
  }

  status = 0;

cleanup:
  tt_tensor_free(&a);
  tt_tensor_free(&b);
  tt_tensor_free(&naive);
  tt_tensor_free(&tiled);
  return status;
}

static int run_multitile_case(void) {
  tt_tensor a = {};
  tt_tensor b = {};
  tt_tensor cpu = {};
  tt_tensor naive = {};
  tt_tensor tiled = {};
  const size_t a_shape[] = {19, 35};
  const size_t b_shape[] = {35, 21};
  const size_t out_shape[] = {19, 21};
  int status = 1;

  if (tt_tensor_create(&a, 2, a_shape) != 0 || tt_tensor_create(&b, 2, b_shape) != 0 ||
      tt_tensor_create(&cpu, 2, out_shape) != 0 || tt_tensor_create(&naive, 2, out_shape) != 0 ||
      tt_tensor_create(&tiled, 2, out_shape) != 0) {
    fprintf(stderr, "failed to create tensors for multi-tile CUDA matmul test\n");
    goto cleanup;
  }

  for (size_t i = 0; i < a.numel; ++i) {
    a.data[i] = (float)((int)(i % 13) - 6) * 0.25f;
  }
  for (size_t i = 0; i < b.numel; ++i) {
    b.data[i] = (float)((int)(i % 11) - 5) * 0.2f;
  }

  if (tt_tensor_matmul(&a, &b, &cpu) != 0 || tt_tensor_matmul_cuda(&a, &b, &naive) != 0 ||
      tt_tensor_matmul_tiled_cuda(&a, &b, &tiled) != 0) {
    fprintf(stderr, "multi-tile matmul call failed\n");
    goto cleanup;
  }

  if (check_close("naive", &naive, &cpu, 1e-4f) != 0 ||
      check_close("tiled", &tiled, &cpu, 1e-4f) != 0) {
    goto cleanup;
  }

  status = 0;

cleanup:
  tt_tensor_free(&a);
  tt_tensor_free(&b);
  tt_tensor_free(&cpu);
  tt_tensor_free(&naive);
  tt_tensor_free(&tiled);
  return status;
}

int main(void) {
  if (run_small_case() != 0 || run_multitile_case() != 0) {
    return 1;
  }

  printf("cuda matmul (naive + tiled): [2, 3] @ [3, 4] and [19, 35] @ [35, 21] matched CPU\n");
  printf("invalid inner dimensions and output shape rejected\n");
  printf("tensor CUDA matmul test passed\n");
  return 0;
}
