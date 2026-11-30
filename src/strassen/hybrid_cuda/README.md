# MPI OpenMP and CUDA matrix multiplication

This runner computes the classical product `C = A × B`. MPI distributes contiguous row ranges of `A` and broadcasts `B`. OpenMP schedules local work, and MPI gathers the output rows in order.

Each rank considers CUDA once inside its OpenMP region. If its row range reaches `gpu_min_rows` and it can see a GPU, one OpenMP task sends the largest whole multiple of `gpu_min_rows` rows to the first visible CUDA device. For the remaining rows, OpenMP groups 32-row blocks into at most four tasks per team thread. When CUDA is unavailable, the CPU tasks compute the whole range. A CUDA error is reported and the affected rows are recomputed on the CPU. Each task writes to disjoint output rows.

Only the first MPI rank on each node can submit a CUDA task. Extra ranks on that node use the CPU, so the runner issues at most one CUDA multiplication per node. A one-rank-per-node layout gives each rank access to its local CPU cores and GPU.

## Build and run

Use CMake, an OpenMP-capable C++ compiler, and Open MPI. CMake enables CUDA when it finds a CUDA compiler. A CPU-only build also works with `HYBRID_ENABLE_CUDA=OFF`. When launching a CUDA-enabled binary across mixed nodes, make the linked CUDA runtime available on all nodes. GPU nodes also need a compatible NVIDIA driver.

From the repository root, generate matching CSVs and check the result against the CPU reference.

```bash
(cd output && python3 ../src/strassen/openmp/generate_csv.py 513)
./src/strassen/hybrid_cuda/run.sh 513 512 --check
CUDA_VISIBLE_DEVICES="" ./src/strassen/hybrid_cuda/run.sh 513 512 --check
```

The launcher defaults to one MPI rank, four OpenMP threads per rank, and a GPU row threshold of 512. With 513 rows on one rank and a visible GPU, the first command assigns 512 rows to CUDA and the final row to the CPU. Each rank prints its actual `cuda_rows` and `cpu_rows`. The multiplication timer includes MPI data movement, OpenMP work, and CUDA setup and transfers. `whole_seconds` includes MPI launch, CSV loading, and the optional reference check. Compilation is outside both timings.

Set `CUDA_ARCHITECTURES` if you need a specific CMake GPU architecture. Set `CUDACXX` before the first build to select a CUDA compiler.

## Cluster placement

List the nodes in an Open MPI hostfile. Run from a path available on all nodes, with enough cores on each node for its OpenMP team. The example launches two MPI ranks with eight threads each, one rank on each of two nodes.

```bash
MPI_HOSTFILE=hosts MPI_RANKS=2 OMP_NUM_THREADS=8 \
  ./src/strassen/hybrid_cuda/run.sh 513 128 --check
```

## Performance on one laptop

The tests ran on an Intel Core i9-13900HX and an NVIDIA GeForce RTX 4060 Laptop GPU. Each size used the same disk-backed CSV pair and the same CUDA-enabled binary across configurations. The CPU-only run hid the GPU with `CUDA_VISIBLE_DEVICES=""`. The mixed one-rank run used the default 512-row threshold. The CUDA-only run used a threshold equal to the matrix size. The two-rank test put both ranks on the same node and let the first rank offload its full 1,250-row slab.

Multiplication time includes data distribution, GPU setup and transfers, compute, and the final gather. End-to-end time also includes CSV loading and MPI startup and shutdown. The 2,500 × 2,500 times are medians of three sequential runs with rotated order. The 10,000 × 10,000 times are single runs. Both backends passed the 513 × 513 reference check before timing.

| Matrix size | Configuration | CUDA rows | CPU rows | Multiplication (s) | End to end (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,500 × 2,500 | CPU only, 1 rank × 4 threads | 0 | 2,500 | 1.671 | 3.72 |
| 2,500 × 2,500 | Mixed, 1 rank × 4 threads | 2,048 | 452 | 0.522 | 2.68 |
| 2,500 × 2,500 | CUDA only, 1 rank × 4 threads | 2,500 | 0 | 0.395 | 2.56 |
| 2,500 × 2,500 | Mixed, 2 ranks × 2 threads | 1,250 | 1,250 | 1.463 | 3.62 |
| 10,000 × 10,000 | CPU only, 1 rank × 4 threads | 0 | 10,000 | 115.635 | 126.47 |
| 10,000 × 10,000 | Mixed, 1 rank × 4 threads | 9,728 | 272 | 15.366 | 26.28 |
| 10,000 × 10,000 | CUDA only, 1 rank × 4 threads | 10,000 | 0 | 15.772 | 26.10 |

At 10,000 × 10,000, the CUDA-only run was 7.33× as fast as the CPU-only run inside multiplication and 4.85× end to end. The two GPU-enabled runs finished within 0.18 s of one another end to end.

The first full-size CPU run took 341.021 s for multiplication. On this GCC runtime, the old 32-row task loop requested 313 tasks and executed them on one worker. Grouping those blocks into at most 16 tasks for the four-thread team activated all four workers and brought multiplication time down to 115.635 s. The table uses the corrected build. [GCC task-loop implementation](https://gnu.googlesource.com/gcc/+/trunk/libgomp/taskloop.c)

[Raw benchmark output](../../../output/hybrid-cuda-performance.log)
