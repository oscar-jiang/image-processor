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

    /**
     * @brief generates a random image with the specified dimensions and number of channels
     *
     * motivation: so i don't have to download random images to test different resolutions
     *
     * @param width The width of the image
     * @param height The height of the image
     * @param channels The number of channels in the image
     * @param seed The seed for the random number generator (default: 42)
     * @return Image The generated random image
     */
    Image generate_random_image(int width, int height, int channels, unsigned int seed = 42);

    /**
     * @brief verifies the convolution implementations from GPU and CPU
     */
    void verify_convolution();
} // namespace img