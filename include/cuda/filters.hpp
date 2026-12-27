#pragma once

#include "Image.hpp"

namespace img::cuda
{
    enum class ConvolutionMethod
    {
        naive,
        tiled
    };

    Image box_blur(const Image& input, ConvolutionMethod method = ConvolutionMethod::tiled);
    Image gaussian_blur(const Image& input, ConvolutionMethod method = ConvolutionMethod::tiled);
} // namespace img::cuda
