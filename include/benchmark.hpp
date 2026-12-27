#pragma once

#include "Image.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace img
{
    struct ComparisonResult
    {
        std::size_t total_elements;
        std::size_t mismatched_elements;
        int max_difference;
        double mean_absolute_error;
    };

    struct BenchmarkResult
    {
        double mean_ms;
        double median_ms;
        double min_ms;
        double max_ms;
        double standard_deviation_ms;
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

    /**
     * @brief benchmarks a given operation and measures the time taken to execute it
     *
     * motivation: to measure the performance of different implementations of the same algorithm
     * like CPU vs GPU
     *
     * @param operation The operation to benchmark
     * @param warmup_iterations The number of warm-up iterations to perform before measuring
     * (default: 5)
     * @param iterations The number of iterations to perform for benchmarking (default: 30)
     * @return BenchmarkResult containing the mean, median, min, max, and standard deviation of the
     * execution times in milliseconds
     */
    template <typename Function>
    BenchmarkResult benchmark(Function operation, int warmup_iterations = 5, int iterations = 30);
} // namespace img
