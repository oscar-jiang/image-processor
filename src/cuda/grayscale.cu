#include "cuda/DeviceBuffer.cuh"
#include "cuda/cuda_utils.cuh"
#include "cuda/grayscale.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

// watch this video https://www.youtube.com/watch?v=8sDg-lD1fZQ
namespace img::cuda
{
    __global__ void grayscale_kernel(const std::uint8_t* d_input, std::uint8_t* d_output, int width,
                                     int height, int channels)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        const std::size_t input_index = (y * width + x) * channels;
        // grayscale or grayscale with alpha
        if (channels <= 2)
        {
            d_output[pixel_index] = d_input[input_index];
            return;
        }
        // RGB or RGBA
        const std::uint8_t r = d_input[input_index + 0];
        const std::uint8_t g = d_input[input_index + 1];
        const std::uint8_t b = d_input[input_index + 2];
        d_output[pixel_index] =
            static_cast<uint8_t>(std::round((0.299 * r) + (0.587 * g) + (0.114 * b)));
    }

    Image grayscale(const Image& input)
    {
        if (input.getChannels() == 1)
        {
            return input;
        }

        int width = input.getWidth();
        int height = input.getHeight();
        int channels = input.getChannels();
        Image output(width, height, 1);

        const std::size_t input_pixel_stride = channels * sizeof(std::uint8_t);
        const std::size_t input_row_stride = width * input_pixel_stride;
        const std::size_t input_count = height * input_row_stride;
        const std::size_t output_pixel_stride = output.getChannels() * sizeof(std::uint8_t);
        const std::size_t output_row_stride = width * output_pixel_stride;
        const std::size_t output_count = height * output_row_stride;

        DeviceBuffer<uint8_t> d_input(input_count);
        DeviceBuffer<uint8_t> d_output(output_count);
        d_input.copy_from_host(input.data(), input_count);

        dim3 threadsPerBlock(16, 16); // 256
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 gridSize(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY

        grayscale_kernel<<<gridSize, threadsPerBlock>>>(d_input.data(), d_output.data(), width,
                                                        height, channels);
        img::cuda::check_cuda(cudaGetLastError(), "grayscale_kernel");
        img::cuda::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        d_output.copy_to_host(output.data(), output_count);
        return output;
    }
} // namespace img::cuda
