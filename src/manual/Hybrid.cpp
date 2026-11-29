#define _POSIX_C_SOURCE 200809L

#include <mpi.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../utils/file.h"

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

static void matmul_hybrid_local_ikj(const Matrix *A_local, const Matrix *B, Matrix *C_local)
{
    const int m = A_local->rows;
    const int k = A_local->cols;
    const int n = B->cols;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; i++) {
        double * __restrict__ c_row = &C_local->data[(size_t)i * n];
        const double * __restrict__ a_row = &A_local->data[(size_t)i * k];
        for (int p = 0; p < k; p++) {
            const double a_ip = a_row[p];
            const double * __restrict__ b_row = &B->data[(size_t)p * n];
            for (int j = 0; j < n; j++) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
}

static Matrix *manual_multiply_hybrid(const Matrix *a, const Matrix *b, MPI_Comm comm)
{
    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(comm, &world_rank);
    MPI_Comm_size(comm, &world_size);

    int n = (world_rank == 0 && a) ? a->rows : 0;
    MPI_Bcast(&n, 1, MPI_INT, 0, comm);

    int base_rows = n / world_size;
    int rem = n % world_size;
    int local_rows = base_rows + (world_rank < rem ? 1 : 0);
    int local_elems = local_rows * n;

    std::vector<int> counts;
    std::vector<int> displs;
    if (world_rank == 0) {
        counts.resize(world_size);
        displs.resize(world_size);
        int offset = 0;
        for (int r = 0; r < world_size; r++) {
            int rows_r = base_rows + (r < rem ? 1 : 0);
            counts[r] = rows_r * n;
            displs[r] = offset;
            offset += counts[r];
        }
    }

    Matrix *b_owned = (world_rank == 0) ? nullptr : mat_create(n, n);
    Matrix *b_use   = (world_rank == 0) ? const_cast<Matrix *>(b) : b_owned;
    Matrix *a_local = (local_rows > 0) ? mat_create(local_rows, n) : nullptr;
    Matrix *c_local = (local_rows > 0) ? mat_create(local_rows, n) : nullptr;
    Matrix *c       = (world_rank == 0) ? mat_create(n, n) : nullptr;

    int local_ok = (b_use != nullptr) &&
                   (local_rows == 0 || (a_local != nullptr && c_local != nullptr)) &&
                   (world_rank != 0 || c != nullptr);
    int all_ok = 0;
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, comm);
    if (!all_ok) {
        mat_free(b_owned);
        mat_free(a_local);
        mat_free(c_local);
        mat_free(c);
        return nullptr;
    }

    double dummy = 0.0;
    MPI_Scatterv(world_rank == 0 ? a->data : nullptr,
                 world_rank == 0 ? counts.data() : nullptr,
                 world_rank == 0 ? displs.data() : nullptr,
                 MPI_DOUBLE,
                 a_local ? a_local->data : &dummy,
                 local_elems, MPI_DOUBLE, 0, comm);

    MPI_Bcast(b_use->data, n * n, MPI_DOUBLE, 0, comm);

    if (local_rows > 0) {
        matmul_hybrid_local_ikj(a_local, b_use, c_local);
    }

    MPI_Gatherv(c_local ? c_local->data : &dummy,
                local_elems, MPI_DOUBLE,
                world_rank == 0 ? c->data : nullptr,
                world_rank == 0 ? counts.data() : nullptr,
                world_rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, comm);

    mat_free(b_owned);
    mat_free(a_local);
    mat_free(c_local);
    return c;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int threads_per_rank = omp_get_max_threads();
    int n = 0, verify = 0, ok = 1;
    Matrix *a = nullptr, *b = nullptr;
    if (world_rank == 0) {
        ok = parse_manual_arguments(argc, argv, &n, &verify);
        if (ok) {
            a = load_csv_matrix("A.csv", n);
            b = load_csv_matrix("B.csv", n);
            ok = (a != nullptr && b != nullptr);
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (ok) {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        Matrix *c = manual_multiply_hybrid(a, b, MPI_COMM_WORLD);

        if (world_rank == 0) {
            printf("threads_per_rank=%d\n", threads_per_rank);
            printf("N=%d ranks=%d multiplication_seconds=%.6f\n",
                   n, world_size, MPI_Wtime() - start);
            ok = (c != nullptr);
            if (verify && ok) {
                ok = check_result(a, b, c);
                printf("Correctness check: %s\n", ok ? "PASS" : "FAIL");
            }
            mat_free(c);
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }

    mat_free(a);
    mat_free(b);
    MPI_Finalize();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}