#include "filters.hpp"
#include "algorithm"
#include "cmath"
#include "cstdint"
#include "stdexcept"

namespace img
{
    Image box_blur(const Image& input)
    {
        std::vector<kernel_position> positions = {{-1, -1, 1.0}, {0, -1, 1.0}, {1, -1, 1.0},
                                                  {-1, 0, 1.0},  {0, 0, 1.0},  {1, 0, 1.0},
                                                  {-1, 1, 1.0},  {0, 1, 1.0},  {1, 1, 1.0}};
        return convolve(input, positions, 9.0);
    }

    Image gaussian_blur(const Image& input)
    {
        const std::vector<kernel_position> positions = {{-1, -1, 1}, {0, -1, 2}, {1, -1, 1},
                                                        {-1, 0, 2},  {0, 0, 4},  {1, 0, 2},
                                                        {-1, 1, 1},  {0, 1, 2},  {1, 1, 1}};
        return convolve(input, positions, 16.0);
    }

    Image convolve(const Image& input, const std::vector<kernel_position>& kernel, double divisor)
    {
        if (kernel.size() != 9)
        {
            throw std::invalid_argument("Kernel must have exactly 9 positions.");
        }
        if (divisor == 0.0)
        {
            throw std::invalid_argument("Divisor cannot be zero.");
        }

        Image output = input;
        int width = output.getWidth();
        int height = output.getHeight();
        int colour_channels = input.getChannels() <= 2 ? 1 : 3;

        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                for (int channel = 0; channel < colour_channels; channel++)
                {
                    double sum = apply_kernel_at(input, x, y, channel, kernel);
                    output.at(x, y, channel) = static_cast<std::uint8_t>(
                        std::clamp(std::round(sum / divisor), 0.0, 255.0));
                }
            }
        }
        return output;
    }

    double apply_kernel_at(const Image& input, int x, int y, int channel,
                           const std::vector<kernel_position>& kernel)
    {
        double sum = 0.0;
        for (const auto& [dx, dy, weight] : kernel)
        {
            sum += input.at(x + dx, y + dy, channel) * weight;
        }
        return sum;
    }
} // namespace img