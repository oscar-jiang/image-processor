#include "drawing.hpp"
#include "lane_detection.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace img
{
    void draw_pixel(Image& image, int x, int y, const Colour& colour)
    {
        int width = image.getWidth();
        int height = image.getHeight();

        if (x < 0 || y < 0 || x >= width || y >= height)
        {
            return;
        }

        const int channels = image.getChannels();
        if (channels == 1 || channels == 2)
        {
            const int gray = (299 * colour.r + 587 * colour.g + 114 * colour.b + 500) / 1000;
            image.data()[(y * width + x) * channels] = static_cast<std::uint8_t>(gray);
            return;
        }

        if (channels == 3 || channels == 4)
        {
            auto* pixel = image.data() + (static_cast<std::size_t>(y) * width + x) * channels;
            pixel[0] = colour.r;
            pixel[1] = colour.g;
            pixel[2] = colour.b;
        }
    }

    void draw_line(Image& image, const LineSegment& segment, const Colour& colour)
    {
        int x_start = segment.start.x;
        int y_start = segment.start.y;
        int x_end = segment.end.x;
        int y_end = segment.end.y;

        // finding the absolute difference
        int dx = std::abs(x_end - x_start);
        int dy = std::abs(y_end - y_start);

        // finding the step
        int s_x;
        if (x_start < x_end)
        {
            s_x = 1;
        }
        else
        {
            s_x = -1;
        }
        int s_y;
        if (y_start < y_end)
        {
            s_y = 1;
        }
        else
        {
            s_y = -1;
        }

        // calcuate the error
        int error = dx - dy;
        while (true)
        {
            draw_pixel(image, x_start, y_start, colour);

            if (x_start == x_end && y_start == y_end)
            {
                break;
            }

            // steps the algorithm forward
            const int twice_error = 2 * error;
            if (twice_error > -dy)
            {
                error -= dy;
                x_start += s_x;
            }

            if (twice_error < dx)
            {
                error += dx;
                y_start += s_y;
            }
        }
    }

    std::optional<LineSegment> clip_line(const LineSegment& segment, int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            return std::nullopt;
        }

        double x_start = static_cast<double>(segment.start.x);
        double y_start = static_cast<double>(segment.start.y);
        double x_end = static_cast<double>(segment.end.x);
        double y_end = static_cast<double>(segment.end.y);

        // finding the absolute difference
        double dx = x_end - x_start;
        double dy = y_end - y_start;

        double t_enter = 0;
        double t_exit = 1;

        const std::array<std::pair<double, double>, 4> pq_pairs{{
            {-dx, x_start},
            {dx, width - 1 - x_start},
            {-dy, y_start},
            {dy, height - 1 - y_start},
        }};

        for (const auto& boundary : pq_pairs)
        {
            if (boundary.first == 0.0)
            {
                if (boundary.second < 0.0)
                {
                    return std::nullopt;
                }
                continue;
            }

            const double t = boundary.second / boundary.first;
            if (boundary.first == 0 && boundary.second < 0)
            {
                return std::nullopt;
            }
            else if (boundary.first == 0 && boundary.second >= 0)
            {
                continue;
            }
            else if (boundary.first < 0)
            {
                t_enter = std::max(t_enter, t);
            }
            else if (boundary.first > 0)
            {
                t_exit = std::min(t_exit, t);
            }

            if (t_enter > t_exit)
            {
                return std::nullopt;
            }
        }

        // x(t) = x + t * dx y(t) = y + t * dy <- THE PARAMETRIC EQUATIONS
        x_end = x_start + t_exit * dx;
        y_end = y_start + t_exit * dy;

        x_start = x_start + t_enter * dx;
        y_start = y_start + t_enter * dy;

        x_start = std::round(x_start);
        y_start = std::round(y_start);
        x_end = std::round(x_end);
        y_end = std::round(y_end);

        return LineSegment{
            Point{static_cast<int>(x_start), static_cast<int>(y_start)},
            Point{static_cast<int>(x_end), static_cast<int>(y_end)},
        };
    }

    void draw_filled_circle(Image& image, const Point& centre, int radius, const Colour& colour)
    {
        if (radius < 0)
        {
            throw std::invalid_argument("radius must be positive");
        }

        for (int dy = -radius; dy <= radius; dy++)
        {
            for (int dx = -radius; dx <= radius; dx++)
            {
                const int dx_squared = dx * dx;
                const int dy_squared = dy * dy;
                const int distance_squared = dx_squared + dy_squared;

                // must check to see if pixel is inside of  the cirlce
                if (distance_squared > radius * radius)
                {
                    continue;
                }

                draw_pixel(image, centre.x + dx, centre.y + dy, colour);
            }
        }
    }

    void draw_thick_line(Image& image, const LineSegment& segment, const Colour& colour,
                         int thickness)
    {
        if (thickness <= 0)
        {
            throw std::invalid_argument("thickness must be positive");
        }

        const auto clipped_segment = clip_line(segment, image.getWidth(), image.getHeight());

        if (!clipped_segment.has_value())
        {
            return;
        }

        // same as the algorithm from draw_line
        const int brush_radius = thickness / 2;
        int x_start = clipped_segment->start.x;
        int y_start = clipped_segment->start.y;
        const int x_end = clipped_segment->end.x;
        const int y_end = clipped_segment->end.y;
        const int dx = std::abs(x_end - x_start);
        const int dy = std::abs(y_end - y_start);
        const int s_x = x_start < x_end ? 1 : -1;
        const int s_y = y_start < y_end ? 1 : -1;
        int error = dx - dy;

        while (true)
        {
            draw_filled_circle(image, Point{x_start, y_start}, brush_radius, colour);

            if (x_start == x_end && y_start == y_end)
            {
                break;
            }

            const int twice_error = 2 * error;
            if (twice_error > -dy)
            {
                error -= dy;
                x_start += s_x;
            }
            if (twice_error < dx)
            {
                error += dx;
                y_start += s_y;
            }
        }
    }

    Image draw_lane_overlay(const Image& input, const LaneBoundaries& lanes)
    {
        Image output = input;

        img::Colour green(0, 255, 0);
        img::Colour red(255, 0, 0);

        if (lanes.left.has_value())
        {
            draw_thick_line(output, lanes.left.value(), green, 7);
        }

        if (lanes.right.has_value())
        {
            draw_thick_line(output, lanes.right.value(), red, 7);
        }

        return output;
    }
} // namespace img
