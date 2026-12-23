#include "matrix.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>

void print(const Matrix& a) {
    for (int i=0; i<a.rows(); ++i) {
        for (int j=0; j<a.cols(); ++j) std::cout << std::setw(12) << a(i,j);
        std::cout << '\n';
    }
}

void benchmark() {
    constexpr int n = 768;
    Matrix a(n,n), b(n,n);
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) {
            a(i,j) = (i+3*j)%17;
            b(i,j) = (2*i+j)%13;
        }
    omp_set_dynamic(0);
    double baseline = 0;
    int maxThreads = omp_get_num_procs();
    using Clock = std::chrono::steady_clock;
    for (int threads = 1; threads <= maxThreads; ++threads) {
        omp_set_num_threads(threads);
        int actual;
        #pragma omp parallel
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        double times[5];
        for (double& time : times) {
            auto start = Clock::now();
            Matrix c = a*b;
            time = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        }
        std::sort(times,times+5);
        if (threads==1) baseline = times[2];
        std::cout << std::fixed << std::setprecision(2)
                  << actual << " threads: " << times[2]
                  << " ms, speedup " << baseline/times[2] << "x\n";
    }
}

int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="--bench") {
        benchmark();
        return 0;
    }
    Matrix a{{2,1},{1,2}}, b{{1,2},{3,4}};
    Vector v{1,2};
    std::cout << "A * B:\n";
    print(a*b);
    auto w = a*v;
    std::cout << "A * v: " << w[0] << " " << w[1] << "\nInverse of A:\n";
    print(a.inverse());
    std::cout << "Eigenvalues (real, imaginary):\n";
    for (auto x : a.eigenvalues()) std::cout << x << '\n';
}
