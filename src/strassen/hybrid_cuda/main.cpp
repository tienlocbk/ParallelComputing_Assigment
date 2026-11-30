#include "../../utils/file.h"
#include "cuda/multiply.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <new>
#include <mpi.h>
#include <omp.h>

namespace {

constexpr int default_gpu_min_rows = 512;
constexpr int cpu_task_rows = 32;
using MatrixOwner = std::unique_ptr<Matrix, decltype(&mat_free)>;

void multiply_cpu_rows(const Matrix &a, const Matrix &b, Matrix &c, int first, int end)
{
    Matrix input = {end - first, a.cols, &MAT_AT(&a, first, 0)};
    Matrix output = {end - first, c.cols, &MAT_AT(&c, first, 0)};
    mat_fill(&output, 0.0);
    mat_mul_naive_into(&input, &b, &output);
}

/* At most one CUDA task per eligible rank. Its output and the CPU tail are disjoint. */
int multiply_local(const Matrix &a, const Matrix &b, Matrix &c, int gpu_min_rows,
                   bool can_use_node_gpu)
{
    int gpu_rows = 0;
    int completed_gpu_rows = 0;
    #pragma omp parallel default(none) shared(a, b, c, gpu_min_rows, can_use_node_gpu, gpu_rows, completed_gpu_rows)
    {
        #pragma omp single
        {
            // Bound the task count as the local row range grows.
            int cpu_tasks = 4 * omp_get_num_threads();
            if (can_use_node_gpu && a.rows >= gpu_min_rows && cuda_available())
                gpu_rows = a.rows - a.rows % gpu_min_rows;

            #pragma omp taskgroup
            {
                if (gpu_rows) {
                    #pragma omp task default(none) shared(a, b, c, gpu_rows, completed_gpu_rows)
                    {
                        if (cuda_multiply_rows(a.data, b.data, c.data, gpu_rows, a.cols))
                            completed_gpu_rows = gpu_rows;
                    }
                }
                #pragma omp taskloop nogroup num_tasks(cpu_tasks) default(none) shared(a, b, c, gpu_rows)
                for (int first = gpu_rows; first < a.rows; first += cpu_task_rows) {
                    multiply_cpu_rows(a, b, c, first, std::min(first + cpu_task_rows, a.rows));
                }
            }

            // A failed device transfer may have written part of the output.
            if (gpu_rows && !completed_gpu_rows) {
                #pragma omp taskloop num_tasks(cpu_tasks) default(none) shared(a, b, c, gpu_rows)
                for (int first = 0; first < gpu_rows; first += cpu_task_rows) {
                    multiply_cpu_rows(a, b, c, first, std::min(first + cpu_task_rows, gpu_rows));
                }
            }
        }
    }
    return completed_gpu_rows;
}

int run(int argc, char **argv)
{
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int settings[2] = {};
    int verify = 0;
    MatrixOwner a(nullptr, mat_free), b(nullptr, mat_free), c(nullptr, mat_free);
    if (rank == 0 &&
        parse_arguments(argc, argv, default_gpu_min_rows, &settings[0], &settings[1], &verify)) {
        a.reset(load_csv_matrix("A.csv", settings[0]));
        b.reset(load_csv_matrix("B.csv", settings[0]));
        if (!a || !b) settings[0] = 0;
    }
    MPI_Bcast(settings, 2, MPI_INT, 0, MPI_COMM_WORLD);
    int size = settings[0];
    if (!size) return EXIT_FAILURE;

    int rows = size / ranks + (rank < size % ranks);
    std::unique_ptr<int[]> counts, offsets;
    if (rank == 0) {
        c.reset(mat_create(size, size));
        counts.reset(new (std::nothrow) int[ranks]);
        offsets.reset(new (std::nothrow) int[ranks]);
    } else {
        b.reset(mat_create(size, size));
        if (rows) {
            a.reset(mat_create(rows, size));
            c.reset(mat_create(rows, size));
        }
    }
    int ready = b && (!rows || (a && c)) && (rank != 0 || (counts && offsets));
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ready) {
        if (rank == 0) std::fprintf(stderr, "Could not allocate matrices or MPI row counts.\n");
        return EXIT_FAILURE;
    }

    if (rank == 0) {
        int offset = 0;
        for (int i = 0; i < ranks; ++i) {
            counts[i] = (size / ranks + (i < size % ranks)) * size;
            offsets[i] = offset;
            offset += counts[i];
        }
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int node_rank;
    MPI_Comm_rank(node, &node_rank);
    MPI_Comm_free(&node);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Bcast(b->data, size * size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double *input = a ? a->data : nullptr;
    double *output = c ? c->data : nullptr;
    MPI_Scatterv(input, counts.get(), offsets.get(), MPI_DOUBLE,
                 rank == 0 ? MPI_IN_PLACE : input, rows * size, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    Matrix local_a = {rows, size, input};
    Matrix local_c = {rows, size, output};
    int gpu_rows = rows ? multiply_local(local_a, *b, local_c, settings[1], node_rank == 0) : 0;

    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : output, rows * size, MPI_DOUBLE,
                output, counts.get(), offsets.get(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double elapsed = MPI_Wtime() - start;

    const char *backend = !rows ? "idle" : !gpu_rows ? "cpu" : gpu_rows == rows ? "cuda" : "cuda+cpu";
    std::printf("rank=%d node_rank=%d backend=%s rows=%d cuda_rows=%d cpu_rows=%d\n",
                rank, node_rank, backend, rows, gpu_rows, rows - gpu_rows);
    int passed = 1;
    if (rank == 0) {
        std::printf("N=%d ranks=%d threads_per_rank=%d gpu_min_rows=%d multiplication_seconds=%.6f\n",
                    size, ranks, omp_get_max_threads(), settings[1], elapsed);
        if (verify) {
            passed = check_result(a.get(), b.get(), c.get());
            std::printf("Correctness check: %s\n", passed ? "PASS" : "FAIL");
        }
    }
    MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace

int main(int argc, char **argv)
{
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
        return EXIT_FAILURE;
    if (provided < MPI_THREAD_FUNNELED) {
        std::fprintf(stderr, "Hybrid CUDA requires MPI_THREAD_FUNNELED.\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
