#include "../include/LSTM.hpp"
#include <cmath>
#include <fstream>

using RowArr = Eigen::Array<double, 1, Eigen::Dynamic>;

LSTM::LSTM(int inSize, int hidSize, bool returnSequences) : inputSize(inSize), hiddenSize(hidSize), returnSequences(returnSequences) {
    Wx.resize(inputSize, 4 * hiddenSize);
    Wh.resize(hiddenSize, 4 * hiddenSize);
    b = Vec::Zero(4 * hiddenSize);

    // xavier init
    for (int i = 0; i < inputSize; ++i) {
        for (int j = 0; j < 4 * hiddenSize; ++j) {
            Wx(i, j) = Utils::init_uniform(std::sqrt(1.0 / inputSize));
        }
    }
    for (int i = 0; i < hiddenSize; ++i) {
        for (int j = 0; j < 4 * hiddenSize; ++j) {
            Wh(i, j) = Utils::init_uniform(std::sqrt(1.0 / hiddenSize));
        }
    }

    // forget bias 1, remember by default
    b.segment(hiddenSize, hiddenSize).setOnes();
}

std::vector<double> LSTM::forward(const std::vector<double>& input) {
    int seqLen = input.size() / inputSize;
    int H = hiddenSize;
    lastInputs = ConstMatMap(input.data(), seqLen, inputSize);
    hiddenStates = RowMat::Zero(seqLen + 1, H);
    cellStates = RowMat::Zero(seqLen + 1, H);
    gates.resize(seqLen, 4 * H);
    tanhCells.resize(seqLen, H);

    RowMat xw = lastInputs * Wx;

    for (int t = 1; t <= seqLen; ++t) {
        // gates
        RowArr a = (xw.row(t-1) + hiddenStates.row(t-1) * Wh + b.transpose()).array();
        RowArr i = 1.0 / (1.0 + (-a.segment(0, H)).exp());
        RowArr f = 1.0 / (1.0 + (-a.segment(H, H)).exp());
        RowArr g = a.segment(2 * H, H).tanh();
        RowArr o = 1.0 / (1.0 + (-a.segment(3 * H, H)).exp());

        // cell and hidden state
        RowArr c = f * cellStates.row(t-1).array() + i * g;
        RowArr tc = c.tanh();

        gates.row(t-1) << i.matrix(), f.matrix(), g.matrix(), o.matrix();
        cellStates.row(t) = c.matrix();
        tanhCells.row(t-1) = tc.matrix();
        hiddenStates.row(t) = (o * tc).matrix();
    }

    if (returnSequences) {
        return std::vector<double>(hiddenStates.data() + H, hiddenStates.data() + hiddenStates.size());
    }
    return std::vector<double>(hiddenStates.data() + seqLen * H, hiddenStates.data() + hiddenStates.size());
}

std::vector<double> LSTM::backward(const std::vector<double>& outputGradient, double learningRate) {
    int seqLen = lastInputs.rows();
    int H = hiddenSize;
    ConstMatMap dOut(outputGradient.data(), returnSequences ? seqLen : 1, H);

    // bptt
    RowMat dA(seqLen, 4 * H);
    RowArr dh = RowArr::Zero(H);
    RowArr dc = RowArr::Zero(H);
    for (int t = seqLen; t >= 1; --t) {
        if (returnSequences) dh += dOut.row(t-1).array();
        else if (t == seqLen) dh += dOut.row(0).array();

        RowArr i = gates.row(t-1).segment(0, H).array();
        RowArr f = gates.row(t-1).segment(H, H).array();
        RowArr g = gates.row(t-1).segment(2 * H, H).array();
        RowArr o = gates.row(t-1).segment(3 * H, H).array();
        RowArr tc = tanhCells.row(t-1).array();
        RowArr cPrev = cellStates.row(t-1).array();

        dc += dh * o * (1.0 - tc.square());

        RowArr da_i = dc * g * i * (1.0 - i);
        RowArr da_f = dc * cPrev * f * (1.0 - f);
        RowArr da_g = dc * i * (1.0 - g.square());
        RowArr da_o = dh * tc * o * (1.0 - o);
        dA.row(t-1) << da_i.matrix(), da_f.matrix(), da_g.matrix(), da_o.matrix();

        dc = dc * f;
        dh = (dA.row(t-1) * Wh.transpose()).array();
    }

    RowMat dWx = lastInputs.transpose() * dA;
    RowMat dWh = hiddenStates.topRows(seqLen).transpose() * dA;
    Vec db = dA.colwise().sum().transpose();

    std::vector<double> inputGradient(seqLen * inputSize);
    MatMap(inputGradient.data(), seqLen, inputSize).noalias() = dA * Wx.transpose();

    // grad descent
    Wx -= learningRate * dWx;
    Wh -= learningRate * dWh;
    b -= learningRate * db;

    return inputGradient;
}

void LSTM::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(Wx.data()), Wx.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(Wh.data()), Wh.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(b.data()), b.size() * sizeof(double));
}

void LSTM::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(Wx.data()), Wx.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(Wh.data()), Wh.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(b.data()), b.size() * sizeof(double));
}
