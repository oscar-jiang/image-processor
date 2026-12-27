#include "benchmark.hpp"
#include "cuda/filters.hpp"
#include "filters.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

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

    Image generate_random_image(int width, int height, int channels, unsigned int seed)
    {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<> dis(0, 255);

        Image image(width, height, channels);
        for (int i = 0; i < width * height * channels; i++)
        {
            image.data()[i] = dis(gen);
        }

        return image;
    }

    void verify_convolution()
    {
        constexpr std::pair<int, int> dimensions[] = {
            {1920, 1080}, {3840, 2160}, {1280, 720}, {640, 480}};

        for (const auto& [width, height] : dimensions)
        {
            for (int channels = 1; channels <= 4; channels++)
            {
                const Image input = generate_random_image(width, height, channels);
                const auto verify = [&](const char* name, auto cpu_blur, auto gpu_blur)
                {
                    const Image expected = cpu_blur(input);
                    for (auto method :
                         {cuda::ConvolutionMethod::naive, cuda::ConvolutionMethod::tiled})
                    {
                        const auto result = compare_images(expected, gpu_blur(input, method));
                        const char* variant =
                            method == cuda::ConvolutionMethod::naive ? "naive" : "tiled";
                        std::cout << width << 'x' << height << " channels=" << channels << ' '
                                  << name << " CPU vs " << variant
                                  << " GPU: mismatches=" << result.mismatched_elements << '/'
                                  << result.total_elements
                                  << " max_difference=" << result.max_difference
                                  << " mean_absolute_error=" << result.mean_absolute_error << '\n';
                    }
                };

                verify("Gaussian", gaussian_blur, cuda::gaussian_blur);
                verify("Box", box_blur, cuda::box_blur);
            }
        }
    }

    template <typename Function>
    BenchmarkResult benchmark(Function operation, int warmup_iterations = 5, int iterations = 30)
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
} // namespace img

/*

constexpr std::pair<int, int> dimensions[] = {{1, 1},   {1, 17},  {17, 1},  {15, 15},
                                                      {16, 16}, {17, 17}, {32, 48}, {257, 193}};

*/