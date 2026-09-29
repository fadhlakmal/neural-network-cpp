#include "../include/Conv2D.hpp"
#include <cmath>
#include <fstream>

Conv2D::Conv2D(int inC, int inH, int inW, int outC, int kSize) : inChannels(inC), outChannels(outC), inHeight(inH), inWidth(inW), kernelSize(kSize) {
    outHeight = inHeight - kernelSize + 1;
    outWidth = inWidth - kernelSize + 1;

    kernels.resize(outChannels, inChannels * kernelSize * kernelSize);
    biases = Vec::Zero(outChannels);
    lastCols.resize(inChannels * kernelSize * kernelSize, outHeight * outWidth);

    for(int oc = 0; oc < outChannels; ++oc) {
        for(int ic = 0; ic < inChannels; ++ic) {
            for(int ky = 0; ky < kernelSize; ++ky) {
                for(int kx = 0; kx < kernelSize; ++kx) {
                    kernels(oc, (ic * kernelSize + ky) * kernelSize + kx) = Utils::init_uniform(std::sqrt(2.0 / (inChannels * kernelSize * kernelSize)));
                }
            }
        }
    }
}

std::vector<double> Conv2D::forward(const std::vector<double>& input) {
    // im2col: column (oh, ow) holds the input patch that kernel slides over at (oh, ow)
    for (int ic = 0; ic < inChannels; ++ic) {
        for (int ky = 0; ky < kernelSize; ++ky) {
            for (int kx = 0; kx < kernelSize; ++kx) {
                int row = (ic * kernelSize + ky) * kernelSize + kx;
                for (int oh = 0; oh < outHeight; ++oh) {
                    for (int ow = 0; ow < outWidth; ++ow) {
                        lastCols(row, oh * outWidth + ow) = input[getIndex(ic, oh + ky, ow + kx, inHeight, inWidth)];
                    }
                }
            }
        }
    }

    // Y = K·cols + b
    std::vector<double> output(outChannels * outHeight * outWidth);
    MatMap Y(output.data(), outChannels, outHeight * outWidth);
    Y.noalias() = kernels * lastCols;
    Y.colwise() += biases;

    return output;
}

std::vector<double> Conv2D::backward(const std::vector<double>& outputGradient, double learningRate) {
    ConstMatMap dY(outputGradient.data(), outChannels, outHeight * outWidth);

    // dcols = Kᵀ·dY, with K from before the update
    RowMat dCols = kernels.transpose() * dY;

    // dK = dY·colsᵀ, db = row sums of dY
    kernels.noalias() -= learningRate * dY * lastCols.transpose();
    biases -= learningRate * dY.rowwise().sum();

    // col2im: every patch position adds its gradient back onto the input pixel it read
    std::vector<double> inputGradient(inChannels * inHeight * inWidth, 0.0);
    for (int ic = 0; ic < inChannels; ++ic) {
        for (int ky = 0; ky < kernelSize; ++ky) {
            for (int kx = 0; kx < kernelSize; ++kx) {
                int row = (ic * kernelSize + ky) * kernelSize + kx;
                for (int oh = 0; oh < outHeight; ++oh) {
                    for (int ow = 0; ow < outWidth; ++ow) {
                        inputGradient[getIndex(ic, oh + ky, ow + kx, inHeight, inWidth)] += dCols(row, oh * outWidth + ow);
                    }
                }
            }
        }
    }

    return inputGradient;
}

void Conv2D::save_weights(std::ofstream& file) {
    file.write(reinterpret_cast<const char*>(kernels.data()), kernels.size() * sizeof(double));
    file.write(reinterpret_cast<const char*>(biases.data()), biases.size() * sizeof(double));
}

void Conv2D::load_weights(std::ifstream& file) {
    file.read(reinterpret_cast<char*>(kernels.data()), kernels.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(biases.data()), biases.size() * sizeof(double));
}
