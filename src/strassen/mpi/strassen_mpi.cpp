#include "strassen_mpi.h"

#include <vector>

// Quadrants are numbered in row-major order. Each row describes M1 through M7.
static const int left_terms[7][4] = {
    {1,0,0,1}, {0,0,1,1}, {1,0,0,0}, {0,0,0,1},
    {1,1,0,0}, {-1,0,1,0}, {0,1,0,-1}
};
static const int right_terms[7][4] = {
    {1,0,0,1}, {1,0,0,0}, {0,1,0,-1}, {-1,0,1,0},
    {0,0,0,1}, {1,1,0,0}, {0,0,1,1}
};
static const int output_terms[7][4] = {
    {1,0,0,1}, {0,0,1,-1}, {0,1,0,1}, {1,0,1,0},
    {-1,1,0,0}, {0,0,0,1}, {1,0,0,0}
};

static Matrix *allocate(int n, MPI_Comm comm) {
    Matrix *m = mat_create(n, n);
    if (!m) {
        fprintf(stderr, "Could not allocate a %d x %d matrix.\n", n, n);
        MPI_Abort(comm, EXIT_FAILURE);
    }
    return m;
}

// The bounds implement zero padding for inputs and cropping for outputs.
static void combine(Matrix *whole, Matrix *block, const int terms[4], bool assemble) {
    int h = block->rows;
    for (int q = 0; q < 4; ++q) {
        if (!terms[q]) continue;
        int row = (q / 2) * h;
        int col = (q % 2) * h;
        for (int i = 0; i < h && row + i < whole->rows; ++i) {
            for (int j = 0; j < h && col + j < whole->cols; ++j) {
                double &cell = MAT_AT(whole, row + i, col + j);
                double &term = MAT_AT(block, i, j);
                if (assemble) cell += terms[q] * term;
                else term += terms[q] * cell;
            }
        }
    }
}

// Applying Strassen's split `levels` times gives 7^levels independent products.
// Use the fewest levels that give every rank at least one product, and stop
// splitting once the blocks reach the cutoff.
static int split_levels(int n, int cutoff, int ranks) {
    int levels = 1;
    int block = (n + 1) / 2;
    long long products = 7;
    while (products < ranks && block > cutoff) {
        products *= 7;
        block = (block + 1) / 2;
        ++levels;
    }
    return levels;
}

static int power_of_seven(int levels) {
    int result = 1;
    for (int i = 0; i < levels; ++i) result *= 7;
    return result;
}

static Matrix *multiply(Matrix *a, Matrix *b, int n, int cutoff, int levels,
                        MPI_Comm comm, StrassenKernel kernel) {
    int rank, ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    if (ranks == 1) return kernel(a, b, cutoff);


    // ------------------ Broadcast inputs from root ------------------
    if (rank != 0) {
        a = allocate(n, comm);
        b = allocate(n, comm);
    }
    MPI_Bcast(a->data, n * n, MPI_DOUBLE, 0, comm);
    MPI_Bcast(b->data, n * n, MPI_DOUBLE, 0, comm);

    // ------------------ Compute the products assigned to this rank ------------------
    // sizes[l] is the block size after l splits. Product k is described by its
    // base-7 digits, one Strassen product index per level.
    std::vector<int> sizes(levels + 1), digit(levels);
    sizes[0] = n;
    for (int l = 1; l <= levels; ++l) sizes[l] = (sizes[l - 1] + 1) / 2;

    Matrix *sum = allocate(n, comm);
    int products = power_of_seven(levels);
    for (int k = rank; k < products; k += ranks) {
        int rest = k;
        for (int l = levels - 1; l >= 0; --l) {
            digit[l] = rest % 7;
            rest /= 7;
        }

        // Go down: form the operands of the product level by level.
        Matrix *left = a, *right = b;
        for (int l = 0; l < levels; ++l) {
            Matrix *next_left = allocate(sizes[l + 1], comm);
            Matrix *next_right = allocate(sizes[l + 1], comm);
            combine(left, next_left, left_terms[digit[l]], false);
            combine(right, next_right, right_terms[digit[l]], false);
            if (l > 0) {
                mat_free(left);
                mat_free(right);
            }
            left = next_left;
            right = next_right;
        }

        Matrix *product = kernel(left, right, cutoff);
        if (!product) {
            fprintf(stderr, "Rank %d could not multiply the operands for product %d.\n",
                    rank, k + 1);
            MPI_Abort(comm, EXIT_FAILURE);
        }
        mat_free(left);
        mat_free(right);

        // Go up: add the product back level by level, ending in this rank's sum.
        for (int l = levels - 1; l >= 0; --l) {
            Matrix *target = l == 0 ? sum : allocate(sizes[l], comm);
            combine(target, product, output_terms[digit[l]], true);
            mat_free(product);
            product = target;
        }
    }
    // ------------------ Reduce partial output matrices to root ------------------
    void *send_buffer = rank == 0 ? MPI_IN_PLACE : sum->data;
    double *root_buffer = rank == 0 ? sum->data : nullptr;
    MPI_Reduce(send_buffer, root_buffer, n * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (rank != 0) {
        mat_free(a);
        mat_free(b);
        mat_free(sum);
        return nullptr;
    }
    return sum;
}

Matrix *strassen_multiply_mpi(Matrix *a, Matrix *b, int cutoff,
                              MPI_Comm comm, StrassenKernel kernel) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    // ------------------ Broadcast problem size and cutoff ------------------
    int settings[2] = {0, cutoff};
    if (rank == 0) settings[0] = a->rows;
    MPI_Bcast(settings, 2, MPI_INT, 0, comm);
    int n = settings[0];
    cutoff = settings[1];

    // ------------------ Select ranks for the products ------------------
    // Every rank computes the same value, so no extra communication is needed.
    int levels = split_levels(n, cutoff, size);
    int active = 1;
    if (n > cutoff) {
        int products = power_of_seven(levels);
        active = size < products ? size : products;
    }
    MPI_Comm work;
    MPI_Comm_split(comm, rank < active ? 0 : MPI_UNDEFINED, rank, &work);
    if (work == MPI_COMM_NULL) return nullptr;
    Matrix *result = multiply(a, b, n, cutoff, levels, work, kernel);
    MPI_Comm_free(&work);
    return result;
}
