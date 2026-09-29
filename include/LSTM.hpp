#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>

class LSTM : public Layer {
private:
    int inputSize, hiddenSize;
    bool returnSequences;
    RowMat Wx, Wh; // gates stacked as [i | f | g | o]
    Vec b;
    RowMat lastInputs, hiddenStates, cellStates, gates, tanhCells;

public:
    LSTM(int inSize, int hidSize, bool returnSequences = false);
    std::vector<double> forward(const std::vector<double>& input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;

};
