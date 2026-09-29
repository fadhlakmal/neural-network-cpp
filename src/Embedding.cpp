#include "../include/Embedding.hpp"
#include <cmath>
#include <fstream>

Embedding::Embedding(int vocabSize, int embeddingDim) : vocabSize(vocabSize), embeddingDim(embeddingDim) {
    embeddings.resize(vocabSize, embeddingDim);

    for(int i = 0; i < vocabSize; ++i) {
        for(int j = 0; j < embeddingDim; ++j) {
            embeddings(i, j) = Utils::init_uniform(std::sqrt(2.0 / embeddingDim));
        }
    }
}

std::vector<double> Embedding::forward(const std::vector<double>& input) {
    lastInputIndices.clear();
    std::vector<double> output(input.size() * embeddingDim);
    MatMap out(output.data(), input.size(), embeddingDim);

    for (size_t seq_idx = 0; seq_idx < input.size(); ++seq_idx) {
        int vocab_idx = static_cast<int>(input[seq_idx]);
        lastInputIndices.push_back(vocab_idx);
        out.row(seq_idx) = embeddings.row(vocab_idx);
    }

    return output;
}

std::vector<double> Embedding::backward(const std::vector<double>& outputGradient, double learningRate) {
    std::vector<double> inputGradient(lastInputIndices.size(), 0.0);
    ConstMatMap dY(outputGradient.data(), lastInputIndices.size(), embeddingDim);

    for (size_t seq_idx = 0; seq_idx < lastInputIndices.size(); ++seq_idx) {
        embeddings.row(lastInputIndices[seq_idx]) -= learningRate * dY.row(seq_idx);
    }

    return inputGradient;
}

void Embedding::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(embeddings.data()), embeddings.size() * sizeof(double));
}

void Embedding::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(embeddings.data()), embeddings.size() * sizeof(double));
}
