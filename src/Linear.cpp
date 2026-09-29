#include "../include/Linear.hpp"
#include <cmath>
#include <fstream>

Linear::Linear(int inSize, int outSize) : inputSize(inSize), outputSize(outSize) {
    weights.resize(inSize, outSize);
    biases = Vec::Zero(outSize);

    // he init
    for(int i = 0; i < inSize; ++i) {
        for(int j = 0; j < outSize; ++j) {
            weights(i, j) = Utils::init_uniform(std::sqrt(2.0 / inputSize));
        }
    }
}

std::vector<double> Linear::forward(const std::vector<double>& input) {
    lastInput = ConstVecMap(input.data(), inputSize);
    std::vector<double> output(outputSize);

    // y = Wᵀx + b
    VecMap(output.data(), outputSize).noalias() = weights.transpose() * lastInput + biases;
    return output;
}

std::vector<double> Linear::backward(const std::vector<double>& outputGradient, double learningRate) {
    ConstVecMap dY(outputGradient.data(), outputSize);
    std::vector<double> inputGradient(inputSize);

    // dx = W·dy, with W from before the update
    VecMap(inputGradient.data(), inputSize).noalias() = weights * dY;

    // dW = x·dyᵀ, db = dy
    weights.noalias() -= learningRate * lastInput * dY.transpose();
    biases -= learningRate * dY;

    return inputGradient;
}

void Linear::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(biases.data()), biases.size() * sizeof(double));
}

void Linear::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(biases.data()), biases.size() * sizeof(double));
}
