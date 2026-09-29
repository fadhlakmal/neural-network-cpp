#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>

// takes a whole sequence per forward call, flattened as seqLen x inputSize (same as Embedding's output)
// returns the last hidden state, or every hidden state (seqLen x hiddenSize) if returnSequences
class RNN : public Layer {
private:
    int inputSize, hiddenSize;
    bool returnSequences;
    RowMat Wxh, Whh; // inputSize x hiddenSize, hiddenSize x hiddenSize
    Vec bh;
    RowMat lastInputs;   // seqLen x inputSize, row t-1 is x_t
    RowMat hiddenStates; // (seqLen + 1) x hiddenSize, row t is h_t, row 0 is h_0 = 0

public:
    RNN(int inSize, int hidSize, bool returnSequences = false);
    std::vector<double> forward(const std::vector<double>& input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;

};
