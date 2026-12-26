#include "Image.hpp"

namespace img::cuda
{
    Image box_blur(const Image& input);
    Image gaussian_blur(const Image& input);
}