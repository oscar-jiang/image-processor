#include "Image.hpp"

namespace img
{
    struct ComparisonResult
    {
        std::size_t total_elements;
        std::size_t mismatched_elements;
        int max_difference;
        double mean_absolute_error;
    };

    /**
     * @brief compares two images and returns the Mean Absolute Error between the two images
     *
     * motivation: measure how difference the two images are if using the GPU vs the CPU
     * implementations of the same algorhithm.
     *
     * @param expected The expected image
     * @param actual The actual image
     * @return ComparisonResult containing the total number of elements, number of mismatched
     * elements, maximum difference, and mean absolute error
     */
    ComparisonResult compare_images(const Image& expected, const Image& actual);


    
} // namespace img