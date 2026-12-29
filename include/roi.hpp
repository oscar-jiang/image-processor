#pragma once

#include "Image.hpp"

namespace img
{
    /**
     * @brief a point in the image
     */
    struct Point
    {
        int x;
        int y;
    };

    /**
     * @brief a trapezoid shape region of interest
     *
     * motivation: this will help us see where the lane lines are and ignore the rest of the image.
     * this reduces the amount of pixels and noise for the algorithm to process. a trapezoid shape
     * is good because road lines converge in the distance, like wide on the bottom and skinny on
     * the top
     *
     */
    struct Trapezoid
    {
        Point bottom_left;
        Point top_left;
        Point top_right;
        Point bottom_right;
    };

    /**
     *
     * @brief applies the trapezoid shape to the image
     *
     * we can try different trapezoid shapes to see which one is the best for the algorithm
     *
     * @param input the input image
     * @param roi the trapezoid shape to apply to the image
     * @return Image the masked image
     */
    Image apply_roi(const Image& input, const Trapezoid& roi);

    /**
     *
     * @brief returns a trapezoid that represents the default region of road.
     *
     * there are hardcoded values for the trapezoid shape
     *
     * @param width the width of the image
     * @param height the height of the image
     * @return Trapezoid the trapezoid that represents the default region of road
     */
    Trapezoid default_road_roi(int width, int height);
} // namespace img