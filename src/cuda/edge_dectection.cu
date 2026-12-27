#include "cuda/edge_detection.hpp"
#include <stdexcept>

namespace img::cuda
{
    __constant__ int SOBEL_X[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    __constant__ int SOBEL_Y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

    Image sobel(const Image& input)
    {
        throw std::runtime_error("Sobel edge detection is not implemented yet.");
    }

} // namespace img::cuda