#include "algorithm"
#include "cmath"
#include "cstdint"
#include "cuda/DeviceBuffer.cuh"
#include "cuda/adjustments.hpp"
#include "cuda/grayscale.hpp"

/**
 * @brief Namespace for CUDA image processing operations.
 *
 * Strategy pattern for image adjustments using CUDA kernel.
 *
 * motivation: strategy pattern allows for different images to be processed with different
 * operations using the same kernel.
 *
 */
namespace img::cuda
{
    struct Brightness
    {
        int brightness;

        __device__ std::uint8_t operator()(std::uint8_t value) const
        {
            return static_cast<std::uint8_t>(min(max(value + brightness, 0), 255));
        }
    };

    struct Contrast
    {
        double contrast;

        __device__ std::uint8_t operator()(std::uint8_t value) const
        {
            return static_cast<std::uint8_t>(
                round(fmin(fmax(contrast * (value - 128) + 128, 0.0), 255.0)));
        }
    };

    struct Invert
    {
        __device__ std::uint8_t operator()(std::uint8_t value) const
        {
            return static_cast<std::uint8_t>(255 - value);
        }
    };

    struct Threshold
    {
        std::uint8_t threshold;

        __device__ std::uint8_t operator()(std::uint8_t value) const
        {
            if (value >= threshold)
            {
                value = 255;
            }
            else
            {
                value = 0;
            }
            return value;
        }
    };

    template <typename Operation>
    __global__ void transform_kernel(const std::uint8_t* input, std::uint8_t* output, int width,
                                     int height, int channels, Operation operation)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        int colour_channels = channels <= 2 ? 1 : 3;
        for (int c = 0; c < colour_channels; c++)
        {
            std::size_t index = pixel_index * channels + c;
            output[index] = operation(input[index]);
        }

        if (channels == 2 || channels == 4)
        {
            std::size_t alpha_index = pixel_index * channels + (channels - 1);
            output[alpha_index] = input[alpha_index];
        }
    }

    template <typename Operation> Image apply_transform(const Image& input, Operation operation)
    {

        int width = input.getWidth();
        int height = input.getHeight();
        int channels = input.getChannels();
        Image output(width, height, channels);
        std::size_t count = static_cast<std::size_t>(width) * height * channels;
        DeviceBuffer<std::uint8_t> d_input(count);
        DeviceBuffer<std::uint8_t> d_output(count);
        d_input.copy_from_host(input.data(), count);
        dim3 threadsPerBlock(16, 16);
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 gridSize(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY
        transform_kernel<<<gridSize, threadsPerBlock>>>(d_input.data(), d_output.data(), width,
                                                        height, channels, operation);
        img::cuda::check_cuda(cudaGetLastError(), "transform_kernel launch failed");
        img::cuda::check_cuda(cudaDeviceSynchronize(), "transform_kernel execution failed");
        d_output.copy_to_host(output.data(), count);
        return output;
    }

    Image adjust_brightness(const Image& input, int brightness)
    {
        return apply_transform(input, Brightness{std::clamp(brightness, -255, 255)});
    }

    Image adjust_contrast(const Image& input, double contrast)
    {
        return apply_transform(input, Contrast{std::clamp(contrast, 0.0, 2.0)});
    }

    Image invert(const Image& input)
    {
        return apply_transform(input, Invert{});
    }

    Image threshold(const Image& input, std::uint8_t threshold)
    {
        img::Image gs_image = img::cuda::grayscale(input);
        return apply_transform(gs_image, Threshold{threshold});
    }
} // namespace img::cuda