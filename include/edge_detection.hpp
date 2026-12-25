#include "Image.hpp"

namespace img
{
    struct gradient_map
    {
        int width;
        int height;
        std::vector<double> magnitude;
        std::vector<double> direction;
    };

    // Applies the Sobel edge detection filter to the input image and returns the resulting image
    Image sobel(const Image& input);

    // Computes the gradients (magnitude and direction) of the input image using the Sobel kernels
    // and returns a gradient_map struct
    gradient_map compute_gradients(const Image& input);

    // Performs non-maximum suppression on the gradients to thin the edges
    std::vector<double> non_maximum_suppression(const gradient_map& gradients);
} // namespace img