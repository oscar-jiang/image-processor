#include "Image.hpp"

namespace img
{
    struct kernel_position
    {
        int dx;
        int dy;
        double weight;
    };

    Image box_blur(const Image& input);

    Image gaussian_blur(const Image& input);

    // Convolve the input on a 3x3 kernel with given weights and a divisor. The kernel must have
    // exactly 9 positions.
    Image convolve(const Image& input, const std::vector<kernel_position>& kernel, double divisor);

    double apply_kernel_at(const Image& input, int x, int y, int channel,
                           const std::vector<kernel_position>& kernel);
} // namespace img