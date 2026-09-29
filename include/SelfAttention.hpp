#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>
#include <fstream>

class SelfAttention : public Layer {
private:
    int inputDim;
    int headDim;
    int rankDim;
    RowMat W_Q, W_K, W_Vd, W_Vu; // inputDim x headDim, inputDim x headDim, inputDim x rankDim, rankDim x headDim
    int lastSeqLen;
    RowMat last_X, last_Q, last_K, last_V, last_P, last_Hv;

public:
    SelfAttention(int inputDim, int headDim, int rankDim);
    std::vector<double> forward(const std::vector<double>& input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;

};
