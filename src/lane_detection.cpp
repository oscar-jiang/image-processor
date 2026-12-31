#include "lane_detection.hpp"
#include "cuda/edge_detection.hpp"
#include "hough.hpp"
#include "roi.hpp"
#include <cmath>
#include <stdexcept>

namespace img
{
    LaneBoundaries select_lane_boundaries(const std::vector<HoughLine>& lines, const Trapezoid& roi,
                                          int image_width, const LaneConfig& config)
    {
        if (!(config.min_abs_slope >= 0 && config.max_abs_slope >= config.min_abs_slope))
        {
            throw std::invalid_argument("invalid slope thresholds");
        }

        LaneBoundaries boundaries;
        const double centre = image_width / 2.0;
        const int top_y = roi.top_left.y;
        const int bottom_y = roi.bottom_left.y;

        for (const auto& line : lines)
        {
            const auto segment = hough_to_segment(line, top_y, bottom_y);
            if (!segment)
            {
                continue;
            }

            const int bottom_x = segment->end.x;
            const double dx = static_cast<double>(bottom_x) - segment->start.x;
            const double dy = static_cast<double>(bottom_y) - top_y;
            if (dx == 0)
            {
                continue;
            }

            const double slope = dy / dx;
            const double abs_slope = std::abs(slope);
            if (abs_slope < config.min_abs_slope || abs_slope > config.max_abs_slope)
            {
                continue;
            }

            // The first valid candidate on each side has the most votes.
            if (!boundaries.left && slope < 0 && bottom_x < centre)
            {
                boundaries.left = segment;
            }
            else if (!boundaries.right && slope > 0 && bottom_x > centre)
            {
                boundaries.right = segment;
            }

            if (boundaries.left && boundaries.right)
            {
                break;
            }
        }
        return boundaries;
    }

    LaneBoundaries detect_lanes(const Image& input, const LaneDetectionConfig& config)
    {
        int width = input.getWidth();
        int height = input.getHeight();

        Image edges = img::cuda::canny(input, config.canny_low, config.canny_high);
        Trapezoid roi = img::default_road_roi(width, height);
        img::Image masked_edges = img::apply_roi(edges, roi);
        HoughAccumulator acc = img::create_accumulator(width, height);
        HoughTrigTable trig_table = img::create_trig_table(acc.theta_bins);
        img::hough_vote(masked_edges, acc, trig_table);
        std::vector<HoughLine> candidates = img::extract_lines(acc, config.vote_threshold);
        std::vector<HoughLine> unique_lines =
            img::suppress_duplicate_lines(candidates, config.rho_threshold, config.theta_threshold);
        LaneBoundaries boundaries =
            img::select_lane_boundaries(unique_lines, roi, width, config.lane_config);
        return boundaries;
    }
} // namespace img
