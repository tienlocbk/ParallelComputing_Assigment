#include "multiply.h"

bool cuda_available()
{
    return false;
}

bool cuda_multiply_rows(const double *, const double *, double *, int, int)
{
    return false;
}
