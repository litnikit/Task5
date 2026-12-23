#include "matrix.h"
#include <cmath>
#include <utility>

Matrix Matrix::operator*(const Matrix& b) const {
    Matrix c(rows(), b.cols());

    #pragma omp parallel for
    for (int i = 0; i < rows(); i++) {
        for (int k = 0; k < cols(); k++) {
            for (int j = 0; j < b.cols(); j++) {
                c(i, j) += data[i][k] * b(k, j);
            }
        }
    }
    return c;
}

Vector Matrix::operator*(const Vector& v) const {
    Vector result(rows());

    #pragma omp parallel for
    for (int i = 0; i < rows(); i++) {
        for (int j = 0; j < cols(); j++) {
            result[i] += data[i][j] * v[j];
        }
    }
    return result;
}

Matrix Matrix::inverse() const {
    int n = rows();
    Matrix a = *this;
    Matrix result(n, n);
    for (int i = 0; i < n; i++) result(i, i) = 1;

    for (int k = 0; k < n; k++) {
        int p = k;
        for (int i = k + 1; i < n; i++) {
            if (std::abs(a(i, k)) > std::abs(a(p, k))) p = i;
        }
        std::swap(a.data[k], a.data[p]);
        std::swap(result.data[k], result.data[p]);

        double pivot = a(k, k);
        for (int j = 0; j < n; j++) {
            a(k, j) /= pivot;
            result(k, j) /= pivot;
        }

        #pragma omp parallel for
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double factor = a(i, k);
            for (int j = 0; j < n; j++) {
                a(i, j) -= factor * a(k, j);
                result(i, j) -= factor * result(k, j);
            }
        }
    }
    return result;
}
