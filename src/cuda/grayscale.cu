#include "cuda/grayscale.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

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
        const std::size_t input_size = height * input_row_stride;
        const std::size_t output_pixel_stride = output.getChannels() * sizeof(std::uint8_t);
        const std::size_t output_row_stride = width * output_pixel_stride;
        const std::size_t output_size = height * output_row_stride;

        std::uint8_t* d_input = nullptr;
        std::uint8_t* d_output = nullptr;
        cudaError_t input_err = cudaMalloc(&d_input, input_size);
        if (input_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(input_err));
        }
        cudaError_t output_err = cudaMalloc(&d_output, output_size);
        if (output_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(output_err));
        }
        cudaError_t input_copy_err =
            cudaMemcpy(d_input, input.data(), input_size, cudaMemcpyHostToDevice);
        if (input_copy_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(input_copy_err));
        }
        dim3 threadsPerBlock(16, 16); // 256
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 gridSize(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY
        grayscale_kernel<<<gridSize, threadsPerBlock>>>(d_input, d_output, width, height, channels);
        cudaError_t kernel_err = cudaGetLastError();
        if (kernel_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(kernel_err));
        }
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(sync_err));
        }
        cudaError_t output_copy_err =
            cudaMemcpy(output.data(), d_output, output_size, cudaMemcpyDeviceToHost);
        if (output_copy_err != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(output_copy_err));
        }
        cudaFree(d_input);
        cudaFree(d_output);
        return output;
    }
} // namespace img::cuda
