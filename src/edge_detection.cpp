#include "edge_detection.hpp"
#include "algorithm"
#include "cmath"
#include "filters.hpp"
#include "grayscale.hpp"
#include <numbers>

namespace img
{
    static const std::vector<kernel_position> sobel_x = {{-1, -1, -1}, {0, -1, 0}, {1, -1, 1},
                                                         {-1, 0, -2},  {0, 0, 0},  {1, 0, 2},
                                                         {-1, 1, -1},  {0, 1, 0},  {1, 1, 1}};
    static const std::vector<kernel_position> sobel_y = {{-1, -1, -1}, {0, -1, -2}, {1, -1, -1},
                                                         {-1, 0, 0},   {0, 0, 0},   {1, 0, 0},
                                                         {-1, 1, 1},   {0, 1, 2},   {1, 1, 1}};

    Image sobel(const Image& input)
    {
        // convert to grayscale if not already
        Image gray = input.getChannels() == 1 ? input : grayscale(input);
        // apply gaussian blur to reduce noise
        gray = img::gaussian_blur(gray);
        int width = gray.getWidth();
        int height = gray.getHeight();

        Image output(width, height, 1);
        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                // calculate horizontal gradient
                double gx = apply_kernel_at(gray, x, y, 0, sobel_x);
                // calculate vertical gradient
                double gy = apply_kernel_at(gray, x, y, 0, sobel_y);
                // calculate the gradient magnitude
                double magnitude = std::hypot(gx, gy);
                // clamp magnitude to [0, 255]
                output.at(x, y, 0) =
                    static_cast<std::uint8_t>(std::clamp(std::round(magnitude), 0.0, 255.0));
            }
        }
        return output;
    }

    gradient_map compute_gradients(const Image& input)
    {
        // conver to grayscale if not already
        Image gray = input.getChannels() == 1 ? input : grayscale(input);
        gray = img::gaussian_blur(gray);
        int width = gray.getWidth();
        int height = gray.getHeight();
        // still a flatten 2d array, so width * height will give us the size
        gradient_map gradients{width, height, std::vector<double>(width * height, 0.0),
                               std::vector<double>(width * height, 0.0)};
        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                // calculate horizontal gradient
                double gx = apply_kernel_at(gray, x, y, 0, sobel_x);
                // calculate vertical gradient
                double gy = apply_kernel_at(gray, x, y, 0, sobel_y);
                // calculate the gradient magnitude
                double magnitude = std::hypot(gx, gy);
                // calculate the direction and normalize to an angle
                // arctan gives angle between -180 to 180
                double direction = std::atan2(gy, gx) * 180.0 / std::numbers::pi;

                if (direction < 0)
                {
                    direction += 180.0;
                }
                if (direction >= 180.0)
                {
                    direction -= 180.0;
                }

                gradients.magnitude[y * width + x] = magnitude;
                gradients.direction[y * width + x] = direction;
            }
        }
        return gradients;
    }

    std::vector<double> non_maximum_suppression(const gradient_map& gradients) {
        
    }
} // namespace img