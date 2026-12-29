#include "roi.hpp"
#include <cmath>
#include <stdexcept>

namespace img
{
    Image apply_roi(const Image& input, const Trapezoid& roi)
    {
        if (input.getChannels() != 1)
        {
            throw std::invalid_argument("the image is not a single channel");
        }

        const int width = input.getWidth();
        const int height = input.getHeight();

        if (roi.bottom_left.x < 0 || roi.bottom_left.x >= width || roi.bottom_left.y < 0 ||
            roi.bottom_left.y >= height || roi.top_left.x < 0 || roi.top_left.x >= width ||
            roi.top_left.y < 0 || roi.top_left.y >= height || roi.top_right.x < 0 ||
            roi.top_right.x >= width || roi.top_right.y < 0 || roi.top_right.y >= height ||
            roi.bottom_right.x < 0 || roi.bottom_right.x >= width || roi.bottom_right.y < 0 ||
            roi.bottom_right.y >= height)
        {
            throw std::invalid_argument("trapezoid coordinates are out of bounds");
        }

        Image output(width, height, 1);

        for (std::size_t y = 0; y < height; y++)
        {
            for (std::size_t x = 0; x < width; x++)
            {
                const float interpolation_factor =
                    (static_cast<float>(y) - static_cast<float>(roi.top_left.y)) /
                    (static_cast<float>(roi.bottom_left.y) - static_cast<float>(roi.top_left.y));

                const double x_left =
                    std::lerp(roi.top_left.x, roi.bottom_left.x, interpolation_factor);
                const double x_right =
                    std::lerp(roi.top_right.x, roi.bottom_right.x, interpolation_factor);

                for (std::size_t x_index = x_left; x_index <= x_right; x_index++)
                {
                    output.at(x_index, y, 0) = input.at(x_index, y, 0);
                }
            }
        }

        return output;
    }

    Trapezoid default_road_roi(int width, int height)
    {
        int max_x = width - 1;
        int max_y = height - 1;

        Point bottom_left{static_cast<int>(0.1 * max_x), max_y};
        Point top_left{static_cast<int>(0.4 * max_x), static_cast<int>(0.6 * max_y)};
        Point top_right{static_cast<int>(0.6 * max_x), static_cast<int>(0.6 * max_y)};
        Point bottom_right{static_cast<int>(0.9 * max_x), max_y};

        return Trapezoid(bottom_left, top_left, top_right, bottom_right);
    }
} // namespace img