#include "cuda/DeviceBuffer.cuh"
#include "cuda/edge_detection.hpp"
#include "cuda/filters.hpp"
#include "cuda/grayscale.hpp"
#include <stdexcept>
#include <utility>

namespace img::cuda
{
    __constant__ int SOBEL_X[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    __constant__ int SOBEL_Y[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    __constant__ constexpr std::uint8_t STRONG_EDGE = 255;
    __constant__ constexpr std::uint8_t WEAK_EDGE = 75;
    __constant__ constexpr std::uint8_t NON_EDGE = 0;

    __global__ void compute_gradients_kernel(const std::uint8_t* input, double* magnitudes,
                                             double* directions, int width, int height)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        if (x == 0 || x == width - 1 || y == 0 || y == height - 1)
        {
            magnitudes[pixel_index] = 0.0;
            directions[pixel_index] = 0.0;
            return;
        }
        double gx = 0.0;
        double gy = 0.0;
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                const std::size_t x_neighbour = x + dx;
                const std::size_t y_neighbour = y + dy;
                const std::size_t pixel_neighbour = y_neighbour * width + x_neighbour;
                const std::size_t kernel_index = (dy + 1) * 3 + (dx + 1);
                const std::uint8_t pixel_value = input[pixel_neighbour];
                gx += pixel_value * SOBEL_X[kernel_index];
                gy += pixel_value * SOBEL_Y[kernel_index];
            }
        }
        magnitudes[pixel_index] = sqrt(gx * gx + gy * gy);
        double direction = atan2(gy, gx) * 180.0 / M_PI;
        if (direction < 0)
        {
            direction += 180.0;
        }
        if (direction >= 180.0)
        {
            direction -= 180.0;
        }
        directions[pixel_index] = direction;
    }

    __global__ void magnitude_to_image_kernel(const double* magnitudes, std::uint8_t* output,
                                              int width, int height)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;

        const double magnitude = magnitudes[pixel_index];
        double clamped_magnitude = fmin(fmax(magnitude, 0.0), 255.0);
        output[pixel_index] = static_cast<std::uint8_t>(round(clamped_magnitude));
    }

    Image sobel(const Image& input)
    {
        Image gray = input.getChannels() == 1 ? input : img::cuda::grayscale(input);
        gray = img::cuda::gaussian_blur(gray);
        const int width = gray.getWidth();
        const int height = gray.getHeight();
        const std::size_t pixel_count =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

        Image output(width, height, 1);

        DeviceBuffer<std::uint8_t> d_input(pixel_count);
        DeviceBuffer<double> d_magnitudes(pixel_count);
        DeviceBuffer<double> d_directions(pixel_count);
        DeviceBuffer<std::uint8_t> d_output(pixel_count);
        d_input.copy_from_host(gray.data(), pixel_count);

        dim3 threadsPerBlock(16, 16);
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 blocksPerGrid(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY

        compute_gradients_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input.data(), d_magnitudes.data(), d_directions.data(), width, height);

        img::cuda::check_cuda(cudaGetLastError(), "compute_gradients_kernel launch failed");
        img::cuda::check_cuda(cudaDeviceSynchronize(), "compute_gradients_kernel execution failed");

        magnitude_to_image_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_magnitudes.data(), d_output.data(), width, height);

        img::cuda::check_cuda(cudaGetLastError(), "magnitude_to_image_kernel launch failed");
        img::cuda::check_cuda(cudaDeviceSynchronize(),
                              "magnitude_to_image_kernel execution failed");

        d_output.copy_to_host(output.data(), pixel_count);
        return output;
    }

    __global__ void non_maximum_suppression_kernel(const double* magnitudes,
                                                   const double* directions, double* suppressed,
                                                   int width, int height)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        if (x == 0 || x == width - 1 || y == 0 || y == height - 1)
        {
            suppressed[pixel_index] = 0.0;
            return;
        }

        const double magnitude = magnitudes[pixel_index];
        const double direction = directions[pixel_index];

        std::size_t stride;
        if ((0.0 <= direction && direction < 22.5) || (157.5 <= direction && direction < 180.0))
        {
            // left and right, 0 degrees
            stride = 1;
        }
        else if (22.5 <= direction && direction < 67.5)
        {
            // top left and bottom right, 45 degrees
            stride = width + 1;
        }
        else if (67.5 <= direction && direction < 112.5)
        {
            // top and bottom, 90 degrees
            stride = width;
        }
        else
        {
            // top right and bottom left, 135 degrees
            stride = width - 1;
        }

        const double neighbour1 = magnitudes[pixel_index - stride];
        const double neighbour2 = magnitudes[pixel_index + stride];

        suppressed[pixel_index] =
            (magnitude >= neighbour1 && magnitude >= neighbour2) ? magnitude : 0.0;
    }

    __global__ void double_threshold_kernel(const double* suppressed, std::uint8_t* thresholded,
                                            int width, int height, double low_threshold,
                                            double high_threshold)
    {
        if (!(0 < low_threshold && low_threshold < high_threshold))
        {
            return;
        }
        if (width < 0 || height < 0)
        {
            return;
        }
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        const double magnitude = suppressed[pixel_index];

        if (0 <= magnitude && magnitude < low_threshold)
        {
            thresholded[pixel_index] = NON_EDGE;
        }
        else if (low_threshold <= magnitude && magnitude < high_threshold)
        {
            thresholded[pixel_index] = WEAK_EDGE;
        }
        else
        {
            thresholded[pixel_index] = STRONG_EDGE;
        }
    }

    __global__ void hysteresis_propagation_kernel(const std::uint8_t* current, std::uint8_t* next,
                                                  int width, int height, int* changed)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        const std::uint8_t cur_classification = current[pixel_index];
        if (cur_classification != WEAK_EDGE)
        {
            next[pixel_index] = cur_classification;
            return;
        }

        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                if (dx == 0 && dy == 0)
                {
                    continue;
                }
                const std::size_t x_neighbour = x + dx;
                const std::size_t y_neighbour = y + dy;
                if (x_neighbour >= width || y_neighbour >= height)
                {
                    continue;
                }

                if (current[y_neighbour * width + x_neighbour] == STRONG_EDGE)
                {
                    next[pixel_index] = STRONG_EDGE;
                    atomicExch(changed, 1);
                    return;
                }
            }
        }
        next[pixel_index] = WEAK_EDGE;
    }

    __global__ void hysteresis_cleanup_kernel(std::uint8_t* edges, int width, int height)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        if (edges[pixel_index] == WEAK_EDGE)
        {
            edges[pixel_index] = NON_EDGE;
        }
    }

    void hysteresis(DeviceBuffer<std::uint8_t>& current, int width, int height)
    {
        const std::size_t pixel_count =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        DeviceBuffer<std::uint8_t> next(pixel_count);
        DeviceBuffer<int> changed(1);
        dim3 threadsPerBlock(16, 16);
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 blocksPerGrid(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY
        int h_changed = 0;
        do
        {
            h_changed = 0;
            changed.copy_from_host(&h_changed, 1);
            hysteresis_propagation_kernel<<<blocksPerGrid, threadsPerBlock>>>(
                current.data(), next.data(), width, height, changed.data());
            img::cuda::check_cuda(cudaGetLastError(),
                                  "hysteresis_propagation_kernel launch failed");
            changed.copy_to_host(&h_changed, 1);
            std::swap(current, next);
        } while (h_changed != 0); // when no more changes can be made then stop
        hysteresis_cleanup_kernel<<<blocksPerGrid, threadsPerBlock>>>(current.data(), width,
                                                                      height);
        img::cuda::check_cuda(cudaGetLastError(), "hysteresis_cleanup_kernel launch failed");
        img::cuda::check_cuda(cudaDeviceSynchronize(),
                              "hysteresis_cleanup_kernel execution failed");
    }

    Image canny(const Image& input, double low_threshold, double high_threshold)
    {
        if (!(0 < low_threshold && low_threshold < high_threshold))
        {
            throw std::invalid_argument(
                "thresholds must satisfy 0 < low_threshold < high_threshold.");
        }
        Image gray = input.getChannels() == 1 ? input : img::cuda::grayscale(input);
        Image blurred = img::cuda::gaussian_blur(gray);
        const int width = blurred.getWidth();
        const int height = blurred.getHeight();
        const std::size_t pixel_count =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height);

        Image output(width, height, 1);

        /* CREATE ALL DEVICE BUFFERS */
        DeviceBuffer<std::uint8_t> d_input(pixel_count);
        DeviceBuffer<double> d_magnitudes(pixel_count);
        DeviceBuffer<double> d_directions(pixel_count);
        DeviceBuffer<double> d_suppressed(pixel_count);
        DeviceBuffer<std::uint8_t> d_thresholded(pixel_count);
        d_input.copy_from_host(blurred.data(), pixel_count);
        dim3 threadsPerBlock(16, 16);
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 blocksPerGrid(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY

        /* LAUNCH ALL THE KERNALS */
        compute_gradients_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_input.data(), d_magnitudes.data(), d_directions.data(), width, height);
        img::cuda::check_cuda(cudaGetLastError(), "compute_gradients_kernel launch failed");
        non_maximum_suppression_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_magnitudes.data(), d_directions.data(), d_suppressed.data(), width, height);
        img::cuda::check_cuda(cudaGetLastError(), "non_maximum_suppression_kernel launch failed");
        double_threshold_kernel<<<blocksPerGrid, threadsPerBlock>>>(
            d_suppressed.data(), d_thresholded.data(), width, height, low_threshold,
            high_threshold);
        img::cuda::check_cuda(cudaGetLastError(), "double_threshold_kernel launch failed");

        hysteresis(d_thresholded, width, height);
        d_thresholded.copy_to_host(output.data(), pixel_count);

        return output;
    }
} // namespace img::cuda