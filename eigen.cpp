#include "matrix.h"
#include <algorithm>
#include <cmath>

using Complex = std::complex<double>;
using Table = std::vector<std::vector<Complex>>;

static void rotatePair(Table& a, int n, int k, Complex x, Complex y) {
    double r = std::hypot(std::abs(x), std::abs(y));
    if (r == 0) return;
    Complex c = x / r;
    Complex s = y / r;

    for (int j = 0; j < n; j++) {
        Complex u = a[k][j], v = a[k + 1][j];
        a[k][j] = std::conj(c) * u + std::conj(s) * v;
        a[k + 1][j] = -s * u + c * v;
    }
    for (int i = 0; i < n; i++) {
        Complex u = a[i][k], v = a[i][k + 1];
        a[i][k] = c * u + s * v;
        a[i][k + 1] = -std::conj(s) * u + std::conj(c) * v;
    }
}

static Complex getShift(const Table& a, int k) {
    Complex d = a[k][k];
    Complex half = (a[k - 1][k - 1] - d) / 2.0;
    Complex root = std::sqrt(half * half + a[k][k - 1] * a[k - 1][k]);
    if (std::abs(half + root) < std::abs(half - root)) return d + half + root;
    return d + half - root;
}

std::vector<Complex> Matrix::eigenvalues() const {
    int n = rows();
    Table a(n, std::vector<Complex>(n));
    std::vector<Complex> result(n);
    double scale = 0;
    for (const auto& row : data)
        for (double x : row) scale = std::max(scale, std::abs(x));
    if (scale == 0) return result;

    #pragma omp parallel for
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) a[i][j] = data[i][j] / scale;

    for (int j = 0; j < n - 2; j++) {
        for (int i = n - 1; i > j + 1; i--) {
            if (a[i][j] == 0.0) continue;
            rotatePair(a, n, i - 1, a[i - 1][j], a[i][j]);
            a[i][j] = 0;
        }
    }

    for (int k = n - 1; k > 0; k--) {
        int step = 0;
        while (std::abs(a[k][k - 1]) > 1e-13) {
            if (++step > 2000) return {};
            Complex shift = getShift(a, k);
            if (step % 30 == 0) shift = a[k][k] + std::abs(a[k][k - 1]);

            rotatePair(a, k + 1, 0, a[0][0] - shift, a[1][0]);
            for (int i = 1; i < k; i++) {
                rotatePair(a, k + 1, i, a[i][i - 1], a[i + 1][i - 1]);
                a[i + 1][i - 1] = 0;
            }
        }
        result[k] = a[k][k] * scale;
    }
    result[0] = a[0][0] * scale;
    return result;
}
