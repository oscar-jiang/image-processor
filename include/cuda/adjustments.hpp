#include "Image.hpp"

namespace img::cuda
{
    Image adjust_brightness(const Image& input, int brightness);
    Image adjust_contrast(const Image& input, double contrast);
    Image invert(const Image& input);
    Image threshold(const Image& input, std::uint8_t threshold);
}