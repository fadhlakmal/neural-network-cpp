#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>

class Embedding : public Layer {
private:
    int vocabSize;
    int embeddingDim;
    RowMat embeddings; // vocabSize x embeddingDim
    std::vector<int> lastInputIndices;

public:
    Embedding(int vocabSize, int embeddingDim);
    std::vector<double> forward(const std::vector<double>& input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;

};
