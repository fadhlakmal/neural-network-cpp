#include "../include/RNN.hpp"
#include <cmath>
#include <fstream>

RNN::RNN(int inSize, int hidSize, bool returnSequences) : inputSize(inSize), hiddenSize(hidSize), returnSequences(returnSequences) {
    Wxh.resize(inputSize, hiddenSize);
    Whh.resize(hiddenSize, hiddenSize);
    bh = Vec::Zero(hiddenSize);

    // xavier init
    for (int i = 0; i < inputSize; ++i) {
        for (int j = 0; j < hiddenSize; ++j) {
            Wxh(i, j) = Utils::init_uniform(std::sqrt(1.0 / inputSize));
        }
    }
    for (int i = 0; i < hiddenSize; ++i) {
        for (int j = 0; j < hiddenSize; ++j) {
            Whh(i, j) = Utils::init_uniform(std::sqrt(1.0 / hiddenSize));
        }
    }

}

std::vector<double> RNN::forward(const std::vector<double>& input) {
    int seqLen = input.size() / inputSize;
    lastInputs = ConstMatMap(input.data(), seqLen, inputSize);
    hiddenStates = RowMat::Zero(seqLen + 1, hiddenSize);

    // input part of every z_t at once: row t-1 is Wxhᵀx_t
    RowMat xw = lastInputs * Wxh;

    // z_t = Wxhᵀx_t + Whhᵀh_{t-1} + b, h_t = tanh(z_t)
    for (int t = 1; t <= seqLen; ++t) {
        hiddenStates.row(t) = (xw.row(t-1) + hiddenStates.row(t-1) * Whh + bh.transpose()).array().tanh();
    }

    if (returnSequences) {
        return std::vector<double>(hiddenStates.data() + hiddenSize, hiddenStates.data() + hiddenStates.size());
    }
    return std::vector<double>(hiddenStates.data() + seqLen * hiddenSize, hiddenStates.data() + hiddenStates.size());
}

std::vector<double> RNN::backward(const std::vector<double>& outputGradient, double learningRate) {
    int seqLen = lastInputs.rows();
    ConstMatMap dOut(outputGradient.data(), returnSequences ? seqLen : 1, hiddenSize);

    // BPTT: dh_t = (grad from the output at t) + (grad flowing back from h_{t+1})
    // row t-1 of dZ is dz_t
    RowMat dZ(seqLen, hiddenSize);
    Eigen::RowVectorXd dh = Eigen::RowVectorXd::Zero(hiddenSize);
    for (int t = seqLen; t >= 1; --t) {
        if (returnSequences) dh += dOut.row(t-1);
        else if (t == seqLen) dh += dOut.row(0);

        // dz_t = dh_t ⊙ (1 − h_t²)
        dZ.row(t-1) = dh.array() * (1.0 - hiddenStates.row(t).array().square());

        // dh_{t-1} = Whh·dz_t
        dh = dZ.row(t-1) * Whh.transpose();
    }

    // same weights at every step, so their grads sum over time:
    // dWxh = Σ x_t dz_tᵀ = Xᵀ·dZ, dWhh = Σ h_{t-1} dz_tᵀ = H_prevᵀ·dZ, db = Σ dz_t
    RowMat dWxh = lastInputs.transpose() * dZ;
    RowMat dWhh = hiddenStates.topRows(seqLen).transpose() * dZ;
    Vec dbh = dZ.colwise().sum().transpose();

    // dx_t = Wxh·dz_t, one row per timestep
    std::vector<double> inputGradient(seqLen * inputSize);
    MatMap(inputGradient.data(), seqLen, inputSize).noalias() = dZ * Wxh.transpose();

    // grad descent, once per sequence
    Wxh -= learningRate * dWxh;
    Whh -= learningRate * dWhh;
    bh -= learningRate * dbh;

    return inputGradient;
}

void RNN::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(Wxh.data()), Wxh.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(Whh.data()), Whh.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(bh.data()), bh.size() * sizeof(double));
}

void RNN::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(Wxh.data()), Wxh.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(Whh.data()), Whh.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(bh.data()), bh.size() * sizeof(double));
}
