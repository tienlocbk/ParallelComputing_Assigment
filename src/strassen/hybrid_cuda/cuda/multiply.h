#pragma once

/* Multiply the first rows of A by the full square B, writing those rows of C. */
bool cuda_available();
bool cuda_multiply_rows(const double *a, const double *b, double *c, int rows, int columns);
