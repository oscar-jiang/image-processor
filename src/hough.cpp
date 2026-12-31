#include "hough.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace img
{
    constexpr int THETA_BINS = 180; // 0 to 179 degrees

    HoughAccumulator create_accumulator(int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            throw std::invalid_argument("Image dimensions must be positive");
        }
        double max_rho = std::ceil(std::hypot(width, height));
        int rho_bins = static_cast<int>(2 * max_rho + 1);
        int theta_bins = THETA_BINS; // 0 to 179 degrees
        int rho_offset = static_cast<int>(max_rho);
        return HoughAccumulator{rho_bins, theta_bins, rho_offset,
                                std::vector<int>(static_cast<std::size_t>(rho_bins) * theta_bins)};
    }

    HoughTrigTable create_trig_table(int theta_bins)
    {
        if (theta_bins < 0)
        {
            throw std::invalid_argument("theta_bins is less than 0");
        }

        std::vector<double> sin(theta_bins);
        std::vector<double> cos(theta_bins);
        for (int theta = 0; theta < theta_bins; theta++)
        {
            double radians = theta * M_PI / 180.0;
            sin[theta] = std::sin(radians);
            cos[theta] = std::cos(radians);
        }

        return HoughTrigTable{sin, cos};
    }

    void hough_vote(const Image& edges, HoughAccumulator& acc, const HoughTrigTable& table)
    {
        if (edges.getChannels() != 1)
        {
            throw std::invalid_argument("Image is not single-channel");
        }
        if (acc.theta_bins != table.cos_table.size() || acc.theta_bins != table.sin_table.size())
        {
            throw std::invalid_argument("invalid look up table dimensions");
        }

        for (std::size_t y = 0; y < edges.getHeight(); y++)
        {
            for (std::size_t x = 0; x < edges.getWidth(); x++)
            {
                if (edges.at(x, y, 0) == 0)
                {
                    continue;
                }

                for (int theta = 0; theta < acc.theta_bins; theta++)
                {
                    int rho = static_cast<int>(
                        std::round((static_cast<double>(x) * table.cos_table[theta]) +
                                   (static_cast<double>(y) * table.sin_table[theta])));
                    int rho_o = rho + acc.rho_offset;
                    if (rho_o < 0 || rho_o >= acc.rho_bins)
                    {
                        throw std::out_of_range("rho index out of bounds");
                    }
                    // index = row * num_cols + columns
                    std::size_t index = static_cast<std::size_t>(rho_o) * acc.theta_bins + theta;
                    acc.votes[index]++;
                }
            }
        }
    }

    std::vector<HoughLine> extract_lines(const HoughAccumulator& acc, int vote_threshold)
    {
        if (vote_threshold <= 0)
        {
            throw std::invalid_argument("vote_threshold must be positive");
        }
        std::vector<HoughLine> lines;
        for (int rho = 0; rho < acc.rho_bins; rho++)
        {
            for (int theta = 0; theta < acc.theta_bins; theta++)
            {
                std::size_t index = static_cast<size_t>(rho) * acc.theta_bins + theta;

                int votes = acc.votes[index];
                if (votes < vote_threshold)
                {
                    continue;
                }
                double rho_signed = static_cast<double>(rho - acc.rho_offset);
                double theta_radians = theta * M_PI / 180.0;

                lines.push_back({rho_signed, theta_radians, votes});
            }
        }

        std::sort(lines.begin(), lines.end(), [](const HoughLine& first, const HoughLine& second)
                  { return first.votes > second.votes; });
        return lines;
    }

    std::vector<HoughLine> suppress_duplicate_lines(const std::vector<HoughLine>& candidates,
                                                    double rho_threshold, double theta_threshold)
    {
        std::vector<HoughLine> accepted;
        for (std::size_t i = 0; i < candidates.size(); i++)
        {
            bool isDuplicate = false;
            for (std::size_t j = 0; j < accepted.size(); j++)
            {
                int abs_theta = std::abs(candidates[i].theta - accepted[j].theta);
                int abs_rho = std::abs(candidates[i].rho - accepted[j].rho);
                if (abs_theta > M_PI / 2.0)
                {
                    abs_theta = M_PI - abs_theta;
                    abs_rho = std::abs(candidates[i].rho + accepted[j].rho);
                }

                if (abs_theta <= theta_threshold && abs_rho <= rho_threshold)
                {
                    isDuplicate = true;
                    break;
                }
            }
            if (!isDuplicate)
            {
                accepted.push_back(candidates[i]);
            }
        }
        return accepted;
    }

    std::optional<LineSegment> hough_to_segment(const HoughLine& line, int y_top, int y_bottom)
    {
        if (y_top >= y_bottom)
        {
            throw std::invalid_argument("y_top must be less than y_bottom");
        }

        double cos_theta = std::cos(line.theta);
        double sin_theta = std::sin(line.theta);

        // line is vertical if cos(theta) is 0, and horizontal if sin(theta) is 0, well we will
        // divide by zero
        if (std::abs(cos_theta) < 1e-6)
        {
            return std::nullopt;
        }

        int x_top = static_cast<int>(
            std::round((line.rho - static_cast<double>(y_top) * sin_theta) / (cos_theta)));
        int x_bottom = static_cast<int>(
            std::round((line.rho - static_cast<double>(y_bottom) * sin_theta) / (cos_theta)));

        return LineSegment{Point{x_top, y_top}, Point{x_bottom, y_bottom}};
    }
} // namespace img
