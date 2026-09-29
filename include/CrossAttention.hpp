#pragma once
#include "Layer.hpp"
#include "Utils.hpp"
#include <vector>
#include <fstream>

class CrossAttention : public Layer {
private:
    int queryDim;
    int contextDim;
    int headDim;
    int rankDim;

    RowMat W_Q, W_K, W_Vd, W_Vu; // queryDim x headDim, contextDim x headDim, contextDim x rankDim, rankDim x headDim

    int querySeqLen;
    int contextSeqLen;

    RowMat last_query_X, last_context_X;
    RowMat last_Q, last_K, last_V, last_P, last_Hv;
    std::vector<double> last_dX_context;

public:
    CrossAttention(int queryDim, int contextDim, int headDim, int rankDim);
    void set_context(const std::vector<double>& context_features, int seq_len);
    std::vector<double> get_context_gradient();
    std::vector<double> forward(const std::vector<double>& query_input) override;
    std::vector<double> backward(const std::vector<double>& outputGradient, double learningRate) override;
    void save_weights(std::ofstream& file) override;
    void load_weights(std::ifstream& file) override;
};
