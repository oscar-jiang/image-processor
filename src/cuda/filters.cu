#include "cuda/filters.hpp"

namespace img::cuda
{
    struct Kernel3x3
    {
        double weights[9];
        double divisor;
    };

    __global__ void convolve_kernel(
        const std::uint8_t* input,
        std::uint8_t* output,
        int width,
        int height,
        int channels,
        Kernel3x3 kernel)
    {
    }
} // namespace img::cuda