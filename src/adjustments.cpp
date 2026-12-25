#include "adjustments.hpp"
#include "algorithm"
#include "cmath"
#include "cstdint"
#include "grayscale.hpp"

namespace img
{
    Image adjust_brightness(const Image& input, int brightness)
    {
        Image output = input;
        int width = output.getWidth();
        int height = output.getHeight();
        int colour_channels = input.getChannels() <= 2 ? 1 : 3;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int channel = 0; channel < colour_channels; channel++)
                {
                    std::uint8_t value = input.at(x, y, channel);
                    output.at(x, y, channel) =
                        static_cast<std::uint8_t>(std::clamp(value + brightness, 0, 255));
                }
            }
        }
        return output;
    }

    Image adjust_contrast(const Image& input, double contrast)
    {
        Image output = input;
        int width = output.getWidth();
        int height = output.getHeight();
        int colour_channels = input.getChannels() <= 2 ? 1 : 3;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int channel = 0; channel < colour_channels; channel++)
                {
                    std::uint8_t value = input.at(x, y, channel);
                    output.at(x, y, channel) = static_cast<std::uint8_t>(
                        std::round(std::clamp(contrast * (value - 128) + 128, 0.0, 255.0)));
                }
            }
        }
        return output;
    }

    Image invert(const Image& input)
    {
        Image output = input;
        int width = output.getWidth();
        int height = output.getHeight();
        int colour_channels = input.getChannels() <= 2 ? 1 : 3;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int channel = 0; channel < colour_channels; channel++)
                {
                    std::uint8_t value = input.at(x, y, channel);
                    output.at(x, y, channel) = static_cast<std::uint8_t>(255 - value);
                }
            }
        }
        return output;
    }

    Image threshold(const Image& input, uint8_t threshold)
    {
        Image output = img::grayscale(input);
        int width = output.getWidth();
        int height = output.getHeight();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {   
                // modify the pixel value directly
                std::uint8_t& pixel = output.at(x, y, 0);
                if (pixel >= threshold)
                {
                    pixel = 255;
                }
                else
                {
                    pixel = 0;
                }
                output.at(x, y, 0) = pixel;
            }
        }
        return output;
    }
} // namespace img

/*
use clamp
int value_r = r + brightness;
if (value_r > 255) {
    r = 255;
} else if (value_r < 0) {
    r = 0;
} else {
    r = static_cast<std::uint8_t> (value_r);
}

int value_g = g + brightness;
if (value_g > 255) {
    g = 255;
} else if (value_g < 0) {
    g = 0;
} else {
    g = static_cast<std::uint8_t> (value_g);
}

int value_b = b + brightness;
if (value_b > 255) {
    b = 255;
} else if (value_b < 0) {
    b = 0;
} else {
    b = static_cast<std::uint8_t> (value_b);
}

*/