#include "../include/CrossAttention.hpp"
#include <cmath>
#include <fstream>
#include <stdexcept>

CrossAttention::CrossAttention(int queryDim, int contextDim, int headDim, int rankDim) : queryDim(queryDim), contextDim(contextDim), headDim(headDim), rankDim(rankDim), querySeqLen(0), contextSeqLen(0) {

    W_Q.resize(queryDim, headDim);
    W_K.resize(contextDim, headDim);
    W_Vd.resize(contextDim, rankDim);
    W_Vu.resize(rankDim, headDim);

    for (int i = 0; i < W_Q.size(); ++i) {
        W_Q.data()[i] = Utils::init_uniform(std::sqrt(2.0 / queryDim));
    }
    for (int i = 0; i < W_K.size(); ++i) {
        W_K.data()[i] = Utils::init_uniform(std::sqrt(2.0 / contextDim));
    }
    for (int i = 0; i < W_Vd.size(); ++i) {
        W_Vd.data()[i] = Utils::init_uniform(std::sqrt(2.0 / contextDim));
    }
    for (int i = 0; i < W_Vu.size(); ++i) {
        W_Vu.data()[i] = Utils::init_uniform(std::sqrt(2.0 / rankDim));
    }
}

void CrossAttention::set_context(const std::vector<double>& context_features, int seq_len) {
    if (context_features.size() != static_cast<size_t>(seq_len * contextDim)) {
        throw std::invalid_argument("Context features size mismatch.");
    }

    contextSeqLen = seq_len;
    last_context_X = ConstMatMap(context_features.data(), contextSeqLen, contextDim);
}

std::vector<double> CrossAttention::forward(const std::vector<double>& query_input) {
    querySeqLen = query_input.size() / queryDim;
    last_query_X = ConstMatMap(query_input.data(), querySeqLen, queryDim);

    last_Q.noalias() = last_query_X * W_Q;

    // K proj, V down proj, V up proj
    last_K.noalias() = last_context_X * W_K;
    last_Hv.noalias() = last_context_X * W_Vd;
    last_V.noalias() = last_Hv * W_Vu;

    // attn: P = softmax(QKᵀ / √d)
    last_P.noalias() = last_Q * last_K.transpose();
    last_P /= std::sqrt(static_cast<double>(headDim));
    Utils::softmax_rows(last_P);

    // output: Y = PV
    std::vector<double> output(querySeqLen * headDim);
    MatMap(output.data(), querySeqLen, headDim).noalias() = last_P * last_V;

    return output;
}

std::vector<double> CrossAttention::backward(const std::vector<double>& outputGradient, double learningRate) {
    ConstMatMap dY(outputGradient.data(), querySeqLen, headDim);

    // output grad wrt P and V: dP = dY·Vᵀ, dV = Pᵀ·dY
    RowMat dP = dY * last_V.transpose();
    RowMat dV = last_P.transpose() * dY;

    // V up proj grad: dW_Vu = Hvᵀ·dV, dHv = dV·W_Vuᵀ
    RowMat dW_Vu = last_Hv.transpose() * dV;
    RowMat dHv = dV * W_Vu.transpose();

    // V down proj grad: dW_Vd = X_ctxᵀ·dHv
    RowMat dW_Vd = last_context_X.transpose() * dHv;

    // softmax grad: dS = P ⊙ (dP − rowsum(dP ⊙ P)) / √d
    double scale = 1.0 / std::sqrt(static_cast<double>(headDim));
    Vec row_sum = (dP.array() * last_P.array()).rowwise().sum();
    RowMat dS = (last_P.array() * (dP.colwise() - row_sum).array()) * scale;

    // S grad wrt Q and K: dQ = dS·K, dK = dSᵀ·Q
    RowMat dQ = dS * last_K;
    RowMat dK = dS.transpose() * last_Q;

    // Q grad wrt W_Q and query X: dW_Q = X_qᵀ·dQ, dX_q = dQ·W_Qᵀ
    RowMat dW_Q = last_query_X.transpose() * dQ;
    std::vector<double> dX_query(querySeqLen * queryDim);
    MatMap(dX_query.data(), querySeqLen, queryDim).noalias() = dQ * W_Q.transpose();

    // K grad wrt W_K: dW_K = X_ctxᵀ·dK
    RowMat dW_K = last_context_X.transpose() * dK;

    // K and Hv grad wrt context X: dX_ctx = dK·W_Kᵀ + dHv·W_Vdᵀ
    last_dX_context.resize(contextSeqLen * contextDim);
    MatMap(last_dX_context.data(), contextSeqLen, contextDim).noalias() = dK * W_K.transpose() + dHv * W_Vd.transpose();

    // grad descent
    W_Q -= learningRate * dW_Q;
    W_K -= learningRate * dW_K;
    W_Vd -= learningRate * dW_Vd;
    W_Vu -= learningRate * dW_Vu;

    return dX_query;
}

std::vector<double> CrossAttention::get_context_gradient() {
    return last_dX_context;
}

void CrossAttention::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(W_Q.data()), W_Q.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_K.data()), W_K.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_Vd.data()), W_Vd.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(W_Vu.data()), W_Vu.size() * sizeof(double));
}

void CrossAttention::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(W_Q.data()), W_Q.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_K.data()), W_K.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_Vd.data()), W_Vd.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(W_Vu.data()), W_Vu.size() * sizeof(double));
}
