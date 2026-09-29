#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <Eigen/Dense>

// row major so element (i, j) sits at i * cols + j, same as the flat layouts used for save/load
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vec = Eigen::VectorXd;

// zero copy views over std::vector<double>
using MatMap = Eigen::Map<RowMat>;
using ConstMatMap = Eigen::Map<const RowMat>;
using VecMap = Eigen::Map<Vec>;
using ConstVecMap = Eigen::Map<const Vec>;

namespace Utils {
    inline double safelog(double x) {
        return std::log(x + 1e-15);
    }
    std::vector<double> softmax(const std::vector<double>& logits);
    std::vector<double> sigmoid(const std::vector<double>& logits);

    // in place softmax of every row, max subtracted for stability
    void softmax_rows(RowMat& s);

    inline double init_uniform(double bound) {
        return (((double)rand() / RAND_MAX) * 2.0 - 1.0) * bound;
    }
}
