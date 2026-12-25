#include "grayscale.hpp"
#include "Image.hpp"
#include <cmath>

namespace img
{
    Image grayscale(const Image& input)
    {
        // validation before allocating memory
        if (input.getChannels() == 1)
        {
            return input;
        }
        Image gs_image(input.getWidth(), input.getHeight(), 1);
        int width = gs_image.getWidth();
        int height = gs_image.getHeight();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                uint8_t r = input.at(x, y, 0);
                uint8_t g = input.at(x, y, 1);
                uint8_t b = input.at(x, y, 2);
                gs_image.at(x, y, 0) =
                    static_cast<uint8_t>(std::round((0.299 * r) + (0.587 * g) + (0.114 * b)));
            }
        }
        return gs_image;
    }
} // namespace img

/*
        using strides

int width = grayscaleImage.getWidth();
int height = grayscaleImage.getHeight();
int channels = grayscaleImage.getChannels();

std::size_t pixel_stride = channels * sizeof(uint8_t);
std::size_t row_stride = width * pixel_stride;
std::size_t size = height * row_stride;
for (std::size_t row = 0; row < size; row += row_stride) {
    for (std::size_t pixel = 0; pixel < row_stride; pixel += pixel_stride) {
        std::size_t index = row + pixel;
    }
}

*/