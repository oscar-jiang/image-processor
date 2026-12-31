#pragma once

#include "hough.hpp"
#include "roi.hpp"
#include <optional>

namespace img
{

    /**
     * @brief slope thresholds
     *
     * motivation: since other objects that have the same slope as the lanes lines itself, we want
     * to differentiate it using thresholds defined below. for example, a left lane would be left of
     * the image center and has a negative slope. a right lane would be right of the image center
     * and has a positive slope. the two lines should converge at some point towards the upper part
     * of the image/region of interest.
     *
     */
    struct LaneConfig
    {
        double min_abs_slope = 0.3;
        double max_abs_slope = 3.0;
    };

    /**
     * @brief settings for the lane detection
     *
     * motivation: all in one place
     *
     */
    struct LaneDetectionConfig
    {
        double canny_low = 50.0;
        double canny_high = 150.0;

        int vote_threshold = 50;

        double rho_threshold = 10.0;
        double theta_threshold = 3.0 * std::numbers::pi / 180.0;

        LaneConfig lane_config;
    };

    /**
     * @brief a lane is definedd by two lines, a left and a right line. optional is used here
     * because there may be some cases where the lines aren't detected.
     */
    struct LaneBoundaries
    {
        std::optional<LineSegment> left;
        std::optional<LineSegment> right;
    };

    /**
     * @brief gets the lane boundaries based on the image
     *
     * uses the thresholds & centre of the image as described above to figure out what line is what
     *
     */
    LaneBoundaries select_lane_boundaries(const std::vector<HoughLine>& lines, const Trapezoid& roi,
                                          int image_width, const LaneConfig& config);

    /**
     * @brief draws the detected lanes onto the image
     *
     * motivation: THE POINT OF THE ENTIRE PROJECT
     *
     */
    Image draw_lane_overlay(const Image& input, const LaneBoundaries& lanes);

    /**
     * @brief detected the lanes
     *
     * motivation: the point of the entire project
     */
    LaneBoundaries detect_lanes(const Image& input, const LaneDetectionConfig& config);
} // namespace img
