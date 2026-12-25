#include "edge_detection.hpp"
#include "algorithm"
#include "cmath"
#include "filters.hpp"
#include "grayscale.hpp"
#include "stdexcept"
#include <array>
#include <numbers>
#include <queue>
#include <utility>

namespace img
{

    // horizontal
    static const std::vector<kernel_position> sobel_x = {{-1, -1, -1}, {0, -1, 0}, {1, -1, 1},
                                                         {-1, 0, -2},  {0, 0, 0},  {1, 0, 2},
                                                         {-1, 1, -1},  {0, 1, 0},  {1, 1, 1}};
    // vertical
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

    std::vector<double> non_maximum_suppression(const gradient_map& gradients)
    {
        std::vector<double> result(gradients.width * gradients.height, 0.0);

        for (int y = 1; y < gradients.height - 1; y++)
        {
            for (int x = 1; x < gradients.width - 1; x++)
            {
                const int index = y * gradients.width + x;
                double magnitude = gradients.magnitude[index];
                double direction = gradients.direction[index];

                // look at the direction, based on the angle range it gives which angle range
                std::array<offset, 2> neighbours_to_check{};
                if ((0.0 <= direction && direction < 22.5) ||
                    (157.5 <= direction && direction < 180.0))
                {
                    // left and right, 0 degrees
                    neighbours_to_check = {
                        offset{-1, 0},
                        offset{1, 0},
                    };
                }
                else if (22.5 <= direction && direction < 67.5)
                {
                    // top left and bottom right, 45 degrees
                    neighbours_to_check = {
                        offset{-1, -1},
                        offset{1, 1},
                    };
                }
                else if (67.5 <= direction && direction < 112.5)
                {
                    // top and bottom, 90 degrees
                    neighbours_to_check = {
                        offset{0, 1},
                        offset{0, -1},
                    };
                }
                else
                {
                    // top right and bottom left, 135 degrees
                    neighbours_to_check = {
                        offset{-1, 1},
                        offset{1, -1},
                    };
                }

                // check to see if we keep the magnitude relative to neighbours
                int y_first = y + neighbours_to_check[0].dy;
                int x_first = x + neighbours_to_check[0].dx;
                double first_neighbour = gradients.magnitude[y_first * gradients.width + x_first];
                int y_second = y + neighbours_to_check[1].dy;
                int x_second = x + neighbours_to_check[1].dx;
                double second_neighbour =
                    gradients.magnitude[y_second * gradients.width + x_second];

                if (magnitude >= first_neighbour && magnitude >= second_neighbour)
                {
                    // keep
                    result[index] = magnitude;
                }
            }
        }
        return result;
    }

    Image double_threshold(const std::vector<double>& suppressed, int width, int height,
                           double low_threshold, double high_threshold)
    {
        if (!(0 < low_threshold && low_threshold < high_threshold))
        {
            throw std::invalid_argument(
                "thresholds must satisfy 0 < low_threshold < high_threshold.");
        }
        if (width < 0 || height < 0)
        {
            throw std::invalid_argument("width or height is less than 0");
        }
        if (suppressed.size() != static_cast<std::size_t>(width) * height)
        {
            throw std::invalid_argument("supressed vector size does not match image dimensions.");
        }

        Image output(width, height, 1);

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                const std::size_t index = static_cast<std::size_t>(y) * width + x;
                double magnitude = suppressed.at(index);
                if (0 <= magnitude && magnitude < low_threshold)
                {
                    output.at(x, y, 0) = NON_EDGE;
                }
                else if (low_threshold <= magnitude && magnitude < high_threshold)
                {
                    output.at(x, y, 0) = WEAK_EDGE;
                }
                else
                {
                    output.at(x, y, 0) = STRONG_EDGE;
                }
            }
        }
        return output;
    }

    Image hysteresis(const Image& thresholded)
    {
        if (thresholded.getChannels() != 1)
        {
            throw std::invalid_argument("Image must have a single channel.");
        }
        Image output = thresholded;
        const int width = output.getWidth();
        const int height = output.getHeight();
        constexpr std::array<offset, 8> offsets = {
            offset{-1, -1}, offset{0, -1}, offset{1, -1}, offset{-1, 0},
            offset{1, 0},   offset{-1, 1}, offset{0, 1},  offset{1, 1},
        };
        std::queue<std::array<int, 2>> q;
        // O(W * H)
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (output.at(x, y, 0) == STRONG_EDGE)
                {
                    std::array<int, 2> strong{x, y};
                    q.push(strong);
                }
            }
        }

        // O(W * H) multi-source bfs
        while (!q.empty())
        {
            // like q.poll() in java.ArrayDeque
            std::array<int, 2> pos = q.front();
            q.pop();
            for (const auto& [dx, dy] : offsets)
            {
                int x = pos[0] + dx;
                int y = pos[1] + dy;

                if (x < 0 || y < 0 || x >= width || y >= height)
                {
                    continue;
                }
                if (output.at(x, y, 0) == WEAK_EDGE)
                {
                    output.at(x, y, 0) = STRONG_EDGE;
                    q.push({x, y});
                }
            }
        }
        // another O(W * H) traversal?
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                if (output.at(x, y, 0) == WEAK_EDGE)
                {
                    output.at(x, y, 0) = NON_EDGE;
                }
            }
        }
        return output;
    }

    Image canny(const Image& input, double low_threshold, double high_threshold)
    {
        // compute gradient magnitudes and directions
        // perform non-maximum suppression
        const std::vector<double> suppressed = non_maximum_suppression(compute_gradients(input));
        // apply double thresholding
        const Image double_thresholded_image = double_threshold(
            suppressed, input.getWidth(), input.getHeight(), low_threshold, high_threshold);
        // perform edge tracking by hysteresis
        // return final image
        return hysteresis(double_thresholded_image);
    }
} // namespace img

/*
for (const auto& offset : offsets)
{
}
*/