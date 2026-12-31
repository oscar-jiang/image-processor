#include "Image.hpp"
#include "hough.hpp"

namespace img
{
    struct Colour
    {
        std::uint8_t r;
        std::uint8_t g;
        std::uint8_t b;
    };

    /**
     * @brief draws a pixel at (x,y) with a specified colour
     */
    void draw_pixel(Image& image, int x, int y, const Colour& colour);

    /**
     * @brief draws the line onto the image
     *
     * motivation: Bresenham's algorithm will be used
     *  https://en.wikipedia.org/wiki/Bresenham%27s_line_algorithm
     */
    void draw_line(Image& image, const LineSegment& segment, const Colour& colour);

    /**
     * @brief ensures that the line segment lies within the image
     *
     * motivation: sometimes the Hough Transform may produce a line segment that could be drawn
     * outside of the image. this method helps prevetnt that
     */
    std::optional<LineSegment> clip_line(const LineSegment& segment, int width, int height);

    /**
     * @brief the lines a bit thicker using a brush radius
     *
     * motivation: Bresenham's algorithm draws a 1 pixel wide line, we want to see more of the
     * lines, so we will use this method.
     *
     * recall (x - x0)^2 + (y - y0)^2 <= r^2 is the equation of a circle, where (x0, y0) is the
     * center and r is the radius.
     *
     * we can use this to see if the pixel is inside of the filled circle and draw it if it is
     *
     */
    void draw_filled_circle(Image& image, const Point& centre, int radius, const Colour& colour);
    void draw_thick_line(Image& image, const LineSegment& segment, const Colour& colour,
                         int thickness);
} // namespace img