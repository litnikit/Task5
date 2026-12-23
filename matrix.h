#pragma once
#include <complex>
#include <initializer_list>
#include <vector>

class Vector {
    std::vector<double> data;

public:
    explicit Vector(int n) : data(n) {}
    Vector(std::initializer_list<double> values) : data(values) {}

    int size() const { return data.size(); }
    double& operator[](int i) { return data[i]; }
    double operator[](int i) const { return data[i]; }
};

class Matrix {
    std::vector<std::vector<double>> data;

public:
    Matrix(int m, int n) : data(m, std::vector<double>(n)) {}
    Matrix(std::initializer_list<std::vector<double>> rows) : data(rows) {}

    int rows() const { return data.size(); }
    int cols() const { return data[0].size(); }
    double& operator()(int i, int j) { return data[i][j]; }
    double operator()(int i, int j) const { return data[i][j]; }

    Matrix operator*(const Matrix& b) const;
    Vector operator*(const Vector& v) const;
    Matrix inverse() const;
    std::vector<std::complex<double>> eigenvalues() const;
};
