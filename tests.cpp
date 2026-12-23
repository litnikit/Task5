#include "matrix.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdlib>

void check(bool ok) {
    if (!ok) std::exit(1);
}

using C = std::complex<double>;
void spectrum(const Matrix& a, std::initializer_list<C> expected) {
    auto values = a.eigenvalues();
    for (C x : expected) {
        auto it = std::find_if(values.begin(), values.end(),
            [x](C y){ return std::abs(x-y) < 1e-8; });
        check(it != values.end());
        values.erase(it);
    }
    check(values.empty());
}

int main() {
    Matrix a{{1,2,3},{4,5,6}};
    auto b = a * Matrix{{1,2},{3,4},{5,6}};
    check(b(0,0)==22 && b(0,1)==28 && b(1,0)==49 && b(1,1)==64);
    auto v = a * Vector{1,-1,2};
    check(v[0]==5 && v[1]==11);
    auto r = Matrix{{0,2},{1,3}}.inverse();
    check(r(0,0)==-1.5 && r(0,1)==1 && r(1,0)==0.5 && r(1,1)==0);

    Matrix t(64,64);
    Vector ones(64);
    for (int i=0; i<64; ++i) {
        ones[i]=1;
        for (int j=0; j<64; ++j) t(i,j) = i==j ? 65 : 1;
    }
    auto id = t*t.inverse();
    auto sums = t*ones;
    for (int i=0; i<64; ++i) {
        check(sums[i]==128);
        for (int j=0; j<64; ++j) check(std::abs(id(i,j)-(i==j)) < 1e-10);
    }
    auto eig = t.eigenvalues();
    int large = 0;
    for (C x : eig) {
        if (std::abs(x-128.0)<1e-8) ++large;
        else check(std::abs(x-64.0)<1e-8);
    }
    check(large==1);
    spectrum({{0,-1},{1,0}}, {C(0,1),C(0,-1)});
    spectrum({{0,0,6},{1,0,-11},{0,1,6}}, {1,2,3});
    spectrum({{2,1},{1,2}}, {1,3});
    spectrum({{2,1,1},{2,3,2},{3,3,4}}, {1,1,7});
    spectrum({{0,0,1},{1,0,0},{0,1,0}},
             {1,C(-0.5,std::sqrt(0.75)),C(-0.5,-std::sqrt(0.75))});
    spectrum({{4}}, {4});
    spectrum(Matrix(3,3), {0,0,0});
    std::cout << "All tests passed\n";
}
