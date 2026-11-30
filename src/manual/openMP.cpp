#define _POSIX_C_SOURCE 200809L

#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../utils/file.h"
#include "../utils/timer.h"

static int parse_manual_arguments(int argc, char **argv, int *matrix_size, int *verify)
{
    (void)parse_arguments;
    int check_requested = argc > 1 && strcmp(argv[argc - 1], "--check") == 0;
    int value_count = argc - 1 - (check_requested ? 1 : 0);
    if (value_count != 1) {
        fprintf(stderr, "Usage: %s N [--check]\n", argv[0]);
        return 0;
    }

    int size = parse_positive_int(argv[1]);
    if (size == 0) {
        fprintf(stderr, "N must be a positive integer that fits in an int.\n");
        return 0;
    }
    if (size > INT_MAX / size) {
        fprintf(stderr, "N is too large for the matrix index type.\n");
        return 0;
    }

    *matrix_size = size;
    *verify = check_requested;
    return 1;
}

static Matrix *matmul_omp_ikj(const Matrix *A, const Matrix *B)
{
    if (!A || !B || A->cols != B->rows) {
        return nullptr;
    }

    Matrix *C = mat_create(A->rows, B->cols);
    if (!C) {
        return nullptr;
    }

    const int m = A->rows;
    const int k = A->cols;
    const int n = B->cols;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; i++) {
        double * __restrict__ c_row = &C->data[(size_t)i * n];
        const double * __restrict__ a_row = &A->data[(size_t)i * k];
        for (int p = 0; p < k; p++) {
            const double a_ip = a_row[p];
            const double * __restrict__ b_row = &B->data[(size_t)p * n];
            for (int j = 0; j < n; j++) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }

    return C;
}

int main(int argc, char **argv)
{
    int size = 0;
    int check_requested = 0;
    if (!parse_manual_arguments(argc, argv, &size, &check_requested)) {
        return EXIT_FAILURE;
    }

    Matrix *A = load_csv_matrix("A.csv", size);
    if (!A) {
        return EXIT_FAILURE;
    }
    Matrix *B = load_csv_matrix("B.csv", size);
    if (!B) {
        mat_free(A);
        return EXIT_FAILURE;
    }

    double start = timer_now();
    Matrix *C = matmul_omp_ikj(A, B);
    double elapsed = timer_now() - start;

    if (!C) {
        fprintf(stderr, "Could not multiply the matrices.\n");
        mat_free(A);
        mat_free(B);
        return EXIT_FAILURE;
    }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("threads=%d\n", threads);
    printf("N=%d multiplication_seconds=%.6f\n", size, elapsed);

    int passed = 1;
    if (check_requested) {
        passed = check_result(A, B, C);
        printf("Correctness check: %s\n", passed ? "PASS" : "FAIL");
    }

    mat_free(A);
    mat_free(B);
    mat_free(C);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}