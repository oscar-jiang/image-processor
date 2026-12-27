#include "benchmark.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace img
{
    ComparisonResult compare_images(const Image& expected, const Image& actual)
    {
        if (expected.getWidth() != actual.getWidth() || expected.getHeight() != actual.getHeight())
        {
            throw std::invalid_argument("Image dimensions do not match.");
        }
        if (expected.getChannels() != actual.getChannels())
        {
            throw std::invalid_argument("Channel counts do not match.");
        }

        const std::size_t total_num_elements =
            static_cast<std::size_t>(actual.getWidth()) * actual.getHeight() * actual.getChannels();

        std::size_t mismatched_elements = 0;
        int max_difference = 0;
        std::size_t total_absolute_difference = 0;

        for (std::size_t index = 0; index < total_num_elements; index++)
        {
            const int difference = std::abs(expected.data()[index] - actual.data()[index]);
            if (difference > 0)
            {
                mismatched_elements++;
            }
            max_difference = std::max(max_difference, difference);
            total_absolute_difference += difference;
        }

        const double mean_absolute_error = (total_num_elements > 0)
                                               ? (static_cast<double>(total_absolute_difference) /
                                                  static_cast<double>(total_num_elements))
                                               : 0.0;

        return ComparisonResult{total_num_elements, mismatched_elements, max_difference,
                                mean_absolute_error};
    }
} // namespace img