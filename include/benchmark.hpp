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

    const std::vector<std::pair<int, int>> resolutions = {
        {1280, 720},
        {1920, 1080},
        {2560, 1440},
        {3840, 2160},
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
    BenchmarkResult benchmark(Function operation, int warmup_iterations, int iterations)
    {
        if (warmup_iterations < 0 || iterations <= 0)
        {
            throw std::invalid_argument(
                "Warm-up count must be nonnegative and iteration count positive.");
        }

        for (int i = 0; i < warmup_iterations; ++i)
        {
            operation();
        }

        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        std::vector<double> times;
        times.reserve(iterations);
        for (int i = 0; i < iterations; ++i)
        {
            const auto start = Clock::now();
            operation();
            const auto end = Clock::now();
            times.push_back(Milliseconds(end - start).count());
        }

        const double mean = std::accumulate(times.begin(), times.end(), 0.0) / iterations;
        std::sort(times.begin(), times.end());
        const auto middle = times.size() / 2;
        const double median =
            iterations % 2 == 0 ? std::midpoint(times[middle - 1], times[middle]) : times[middle];

        double squared_deviations = 0.0;
        for (double time : times)
        {
            const double deviation = time - mean;
            squared_deviations += deviation * deviation;
        }

        return BenchmarkResult{mean, median, times.front(), times.back(),
                               std::sqrt(squared_deviations / iterations)};
    }

    /**
     *
     * @brief benchmarks gaussian blurs, sobel, and canny comparing the cpu vs gpu implementations
     * of each algorithm
     *
     * motivation: to measure the performance.
     *
     * SPEEDUP = T_CPU / T_GPU
     *  - measures the performance improvement. the sequential CPU implementation would be the
     * baseline while the GPU would be the improved version.
     *  - higher means better performance
     *
     * LATENCY REDUCTION = (1 - T_GPU / T_CPU) * 100%
     *  - how long it takes to process an image compared via the CPU vs GPU implementations
     *
     * THROUGHPUT = (number of pixel) / (time taken to proecss the image) = (width * height) / (1000
     * * median_ms)
     *  - how many pixels can be processed per second
     *
     */
    void benchmark_image_processing();
} // namespace img
