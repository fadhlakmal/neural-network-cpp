#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>

class Linear : public Layer {
private:
    int inputSize;
    int outputSize;
    RowMat weights; // inputSize x outputSize
    Vec biases;
    Vec lastInput;

public:
    Linear(int inSize, int outSize);
    std::vector<double> forward(const std::vector<double>& input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;
};
