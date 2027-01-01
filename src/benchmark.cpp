#include "benchmark.hpp"
#include "cuda/edge_detection.hpp"
#include "cuda/filters.hpp"
#include "edge_detection.hpp"
#include "filters.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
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

    void benchmark_image_processing()
    {
        std::cout << "Resolution   Operation          CPU median (ms)  GPU median (ms)"
                     "   Speedup  Latency reduction  CPU (MPix/s)  GPU (MPix/s)\n";
        for (const auto& [width, height] : resolutions)
        {
            Image test_image = generate_random_image(width, height, 3);

            /* GAUSSIAN BLUR */
            BenchmarkResult cpu_g_blur =
                benchmark([&test_image] { img::gaussian_blur(test_image); }, 5, 30);
            BenchmarkResult naive_gpu_g_blur = benchmark(
                [&test_image]
                { img::cuda::gaussian_blur(test_image, img::cuda::ConvolutionMethod::naive); }, 5,
                30);
            BenchmarkResult tiled_gpu_g_blur = benchmark(
                [&test_image]
                { img::cuda::gaussian_blur(test_image, img::cuda::ConvolutionMethod::tiled); }, 5,
                30);

            /* SOBEL */
            BenchmarkResult cpu_sobel = benchmark([&test_image] { img::sobel(test_image); }, 5, 30);
            BenchmarkResult gpu_sobel =
                benchmark([&test_image] { img::cuda::sobel(test_image); }, 5, 30);

            /* CANNY */
            BenchmarkResult cpu_canny =
                benchmark([&test_image] { img::canny(test_image, 75.0, 150.0); }, 5, 30);
            BenchmarkResult gpu_canny =
                benchmark([&test_image] { img::cuda::canny(test_image, 75.0, 150.0); }, 5, 30);

            const auto resolution = std::to_string(width) + "x" + std::to_string(height);
            std::ostringstream rows;
            rows << std::fixed;
            const double pixels = static_cast<double>(width) * height;
            const auto print_throughput = [&](double median_ms)
            {
                rows << std::setw(14);
                if (median_ms > 0.0)
                    rows << pixels / (1000.0 * median_ms);
                else
                    rows << "N/A";
            };
            const auto print_row =
                [&](const char* operation, const BenchmarkResult& cpu, const BenchmarkResult& gpu)
            {
                const double cpu_ms = cpu.median_ms;
                const double gpu_ms = gpu.median_ms;
                rows << std::left << std::setw(13) << resolution << std::setw(18) << operation
                     << std::right << std::setprecision(3) << std::setw(16) << cpu_ms
                     << std::setw(17) << gpu_ms << std::setprecision(2);

                if (gpu_ms > 0.0)
                    rows << std::setw(9) << cpu_ms / gpu_ms << 'x';
                else
                    rows << std::setw(10) << "N/A";

                if (cpu_ms > 0.0)
                    rows << std::setw(18) << (1.0 - gpu_ms / cpu_ms) * 100.0 << '%';
                else
                    rows << std::setw(19) << "N/A";

                print_throughput(cpu_ms);
                print_throughput(gpu_ms);
                rows << '\n';
            };

            print_row("Gaussian (naive)", cpu_g_blur, naive_gpu_g_blur);
            print_row("Gaussian (tiled)", cpu_g_blur, tiled_gpu_g_blur);
            print_row("Sobel", cpu_sobel, gpu_sobel);
            print_row("Canny", cpu_canny, gpu_canny);
            std::cout << rows.str();
        }
    }
} // namespace img

/*

constexpr std::pair<int, int> dimensions[] = {{1, 1},   {1, 17},  {17, 1},  {15, 15},
                                                      {16, 16}, {17, 17}, {32, 48}, {257, 193}};

*/