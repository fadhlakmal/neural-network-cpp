#include "../include/SelfAttention.hpp"
#include <cmath>
#include <fstream>

SelfAttention::SelfAttention(int inputDim, int headDim, int rankDim) : inputDim(inputDim), headDim(headDim), rankDim(rankDim) {
    W_Q.resize(inputDim, headDim);
    W_K.resize(inputDim, headDim);
    W_Vd.resize(inputDim, rankDim);
    W_Vu.resize(rankDim, headDim);

    for (int i = 0; i < W_Q.size(); ++i) {
        W_Q.data()[i] = Utils::init_uniform(std::sqrt(2.0 / inputDim));
        W_K.data()[i] = Utils::init_uniform(std::sqrt(2.0 / inputDim));
    }
    for (int i = 0; i < W_Vd.size(); ++i) {
        W_Vd.data()[i] = Utils::init_uniform(std::sqrt(2.0 / inputDim));
    }
    for (int i = 0; i < W_Vu.size(); ++i) {
        W_Vu.data()[i] = Utils::init_uniform(std::sqrt(2.0 / inputDim));
    }
}

std::vector<double> SelfAttention::forward(const std::vector<double>& input) {
    lastSeqLen = input.size() / inputDim;
    last_X = ConstMatMap(input.data(), lastSeqLen, inputDim);

    // linear proj
    last_Q.noalias() = last_X * W_Q;
    last_K.noalias() = last_X * W_K;

    // down proj, up proj
    last_Hv.noalias() = last_X * W_Vd;
    last_V.noalias() = last_Hv * W_Vu;

    // attn: P = softmax(QKᵀ / √d)
    last_P.noalias() = last_Q * last_K.transpose();
    last_P /= std::sqrt(static_cast<double>(headDim));
    Utils::softmax_rows(last_P);

    // output: Y = PV
    std::vector<double> output(lastSeqLen * headDim);
    MatMap(output.data(), lastSeqLen, headDim).noalias() = last_P * last_V;

    return output;
}

std::vector<double> SelfAttention::backward(const std::vector<double>& outputGradient, double learningRate) {
    ConstMatMap dY(outputGradient.data(), lastSeqLen, headDim);

    // dP = dY·Vᵀ, dV = Pᵀ·dY
    RowMat dP = dY * last_V.transpose();
    RowMat dV = last_P.transpose() * dY;

    // up proj grad: dW_Vu = Hvᵀ·dV, dHv = dV·W_Vuᵀ
    RowMat dW_Vu = last_Hv.transpose() * dV;
    RowMat dHv = dV * W_Vu.transpose();

    // down proj grad: dW_Vd = Xᵀ·dHv
    RowMat dW_Vd = last_X.transpose() * dHv;

    // attn grad: dS = P ⊙ (dP − rowsum(dP ⊙ P)) / √d
    double scale = 1.0 / std::sqrt(static_cast<double>(headDim));
    Vec row_sum = (dP.array() * last_P.array()).rowwise().sum();
    RowMat dS = (last_P.array() * (dP.colwise() - row_sum).array()) * scale;

    // dQ = dS·K, dK = dSᵀ·Q
    RowMat dQ = dS * last_K;
    RowMat dK = dS.transpose() * last_Q;

    // dW_Q = Xᵀ·dQ, dW_K = Xᵀ·dK
    RowMat dW_Q = last_X.transpose() * dQ;
    RowMat dW_K = last_X.transpose() * dK;

    // dX = dHv·W_Vdᵀ + dQ·W_Qᵀ + dK·W_Kᵀ
    std::vector<double> dX(lastSeqLen * inputDim);
    MatMap(dX.data(), lastSeqLen, inputDim).noalias() = dHv * W_Vd.transpose() + dQ * W_Q.transpose() + dK * W_K.transpose();

    // grad descent
    W_Q -= learningRate * dW_Q;
    W_K -= learningRate * dW_K;
    W_Vd -= learningRate * dW_Vd;
    W_Vu -= learningRate * dW_Vu;

    return dX;
}

void SelfAttention::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(W_Q.data()), W_Q.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_K.data()), W_K.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_Vd.data()), W_Vd.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_Vu.data()), W_Vu.size() * sizeof(double));
}

void SelfAttention::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(W_Q.data()), W_Q.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_K.data()), W_K.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_Vd.data()), W_Vd.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_Vu.data()), W_Vu.size() * sizeof(double));
}
