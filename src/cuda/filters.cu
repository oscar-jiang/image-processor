#include "algorithm"
#include "cmath"
#include "cstdint"
#include "cuda/DeviceBuffer.cuh"
#include "cuda/filters.hpp"
#include "stdexcept"

namespace img::cuda
{
    enum class ConvolutionMethod
    {
        naive,
        tiled
    };

    struct Kernel3x3
    {
        double weights[9];
        double divisor;
    };

    constexpr int BLOCK_SIZE = 16;
    constexpr int RADIUS = 1;
    constexpr int TILE_SIZE = BLOCK_SIZE + 2 * RADIUS;
    constexpr int MAX_CHANNELS = 4;

    __global__ void convolve_kernel(const std::uint8_t* input, std::uint8_t* output, int width,
                                    int height, int channels, Kernel3x3 kernel)
    {
        const std::size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height)
        {
            return;
        }
        const std::size_t pixel_index = y * width + x;
        // must perserve the boundary pixels, RGB and any alpha channels
        // and return this thread after
        if (x == 0 || y == 0 || x == width - 1 || y == height - 1)
        {
            for (int c = 0; c < channels; c++)
            {
                std::size_t index = pixel_index * channels + c;
                output[index] = input[index];
            }
            return;
        }
        int colour_channels = channels <= 2 ? 1 : 3;
        for (int c = 0; c < colour_channels; c++)
        {
            double sum = 0.0;
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    const std::size_t x_neighbour = x + dx;
                    const std::size_t y_neighbour = y + dy;
                    const std::size_t pixel_index_neighbour = y_neighbour * width + x_neighbour;
                    const double weight_neighbour = kernel.weights[(dy + 1) * 3 + (dx + 1)];
                    sum += input[pixel_index_neighbour * channels + c] * weight_neighbour;
                }
            }

            output[pixel_index * channels + c] =
                static_cast<std::uint8_t>(fmin(fmax(round(sum / kernel.divisor), 0.0), 255.0));
        }
        if (channels == 2 || channels == 4)
        {
            std::size_t alpha_index = pixel_index * channels + (channels - 1);
            output[alpha_index] = input[alpha_index];
        }
    }

    __global__ void convolve_tiled_kernel(const std::uint8_t* input, std::uint8_t* output,
                                          int width, int height, int channels, Kernel3x3 kernel)
    {
        __shared__ std::uint8_t tile[TILE_SIZE][TILE_SIZE][MAX_CHANNELS];

        /* COOPERATIVE LOADING STEP */
        // Calculate the flattened thread ID.
        const std::size_t thread_id = threadIdx.y * blockDim.x + threadIdx.x;

        // Calculate the total number of threads per block.
        const std::size_t threads_per_block = blockDim.x * blockDim.y;

        // Calculate the total number of pixels in the tile.
        const std::size_t tiles_num_pixels = (TILE_SIZE) * (TILE_SIZE);

        //  Calculate the global origin of the shared memory tile.
        const int tile_origin_x = static_cast<int>(blockIdx.x * blockDim.x) - RADIUS;
        const int tile_origin_y = static_cast<int>(blockIdx.y * blockDim.y) - RADIUS;

        // Loop through the tile indices assigned to this thread.
        for (std::size_t tile_index = thread_id; tile_index < tiles_num_pixels;
             tile_index += threads_per_block)
        {
            // Convert the flattened tile index into tile_x and tile_y.
            const int tile_x = tile_index % TILE_SIZE;
            const int tile_y = tile_index / TILE_SIZE;

            // Calculate global input coordinates.
            const int global_x = tile_origin_x + tile_x;
            const int global_y = tile_origin_y + tile_y;

            // Check whether the input coordinates are valid.
            if (global_x < 0 || global_y < 0 || global_x >= width || global_y >= height)
            {
                // Zero-fill invalid tile positions.
                for (int c = 0; c < channels; c++)
                {
                    tile[tile_y][tile_x][c] = 0;
                }
            }
            else
            {
                // Load all channels into shared memory.
                for (int c = 0; c < channels; c++)
                {
                    tile[tile_y][tile_x][c] = input[(global_y * width + global_x) * channels + c];
                }
            }
        }

        /* SYNC BARRIER */
        __syncthreads();

        /* COMPUTATION */
        // Calculate this thread's global output coordinates.
        const int global_thread_output_x = tile_origin_x + RADIUS + threadIdx.x;
        const int global_thread_output_y = tile_origin_y + RADIUS + threadIdx.y;

        // Return if the output coordinates are outside the image.
        if (global_thread_output_x < 0 || global_thread_output_y < 0 ||
            global_thread_output_x >= width || global_thread_output_y >= height)
        {
            return;
        }

        // Calculate this thread's corresponding centre in shared memory.
        const int thread_centre_x = threadIdx.x + RADIUS;
        const int thread_centre_y = threadIdx.y + RADIUS;

        // Copy border pixels unchanged and return.
        if (global_thread_output_x == 0 || global_thread_output_y == 0 ||
            global_thread_output_x == width - 1 || global_thread_output_y == height - 1)
        {
            for (int c = 0; c < channels; c++)
            {
                output[(global_thread_output_y * width + global_thread_output_x) * channels + c] =
                    tile[thread_centre_y][thread_centre_x][c];
            }
            return;
        }

        int colour_channels = channels <= 2 ? 1 : 3;

        for (int c = 0; c < colour_channels; c++)
        {
            double sum = 0;
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    const std::size_t x_neighbour = thread_centre_x + dx;
                    const std::size_t y_neighbour = thread_centre_y + dy;
                    const double weight_neighbour = kernel.weights[(dy + 1) * 3 + (dx + 1)];
                    sum += tile[y_neighbour][x_neighbour][c] * weight_neighbour;
                }
            }
            output[(global_thread_output_y * width + global_thread_output_x) * channels + c] =
                static_cast<std::uint8_t>(fmin(fmax(round(sum / kernel.divisor), 0.0), 255.0));
        }
        // Preverse alpha channels if need.
        if (channels == 2 || channels == 4)
        {
            output[(global_thread_output_y * width + global_thread_output_x) * channels +
                   (channels - 1)] = tile[thread_centre_y][thread_centre_x][channels - 1];
        }
    }

    Image convolve(const Image& input, const Kernel3x3& kernel,
                   ConvolutionMethod method = ConvolutionMethod::tiled)
    {
        if (kernel.divisor == 0.0)
        {
            throw std::invalid_argument("Divisor cannot be zero.");
        }
        int width = input.getWidth();
        int height = input.getHeight();
        int channels = input.getChannels();
        Image output(width, height, channels);

        std::size_t count = static_cast<std::size_t>(width) * height * channels;
        DeviceBuffer<std::uint8_t> d_input(count);
        DeviceBuffer<std::uint8_t> d_output(count);
        d_input.copy_from_host(input.data(), count);
        dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
        const unsigned int numBlocksX = (width + threadsPerBlock.x - 1) / threadsPerBlock.x;
        const unsigned int numBlocksY = (height + threadsPerBlock.y - 1) / threadsPerBlock.y;
        dim3 blocksPerGrid(numBlocksX, numBlocksY, 1); // numBlocksX * numBlocksY
        if (method == ConvolutionMethod::tiled)
        {
            convolve_tiled_kernel<<<blocksPerGrid, threadsPerBlock>>>(
                d_input.data(), d_output.data(), width, height, channels, kernel);
        }
        else
        {
            convolve_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input.data(), d_output.data(),
                                                                width, height, channels, kernel);
        }
        img::cuda::check_cuda(cudaGetLastError(), "convolve_kernel launch failed");
        img::cuda::check_cuda(cudaDeviceSynchronize(), "convolve_kernel execution failed");
        d_output.copy_to_host(output.data(), count);
        return output;
    }

    Image box_blur(const Image& input, ConvolutionMethod method = ConvolutionMethod::tiled)
    {
        Kernel3x3 box_kernel = {
            {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
            9.0,
        };

        return convolve(input, box_kernel);
    }

    Image gaussian_blur(const Image& input, ConvolutionMethod method = ConvolutionMethod::tiled)
    {
        Kernel3x3 gaussian_kernel = {
            {1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0},
            16.0,
        };

        return convolve(input, gaussian_kernel);
    }
} // namespace img::cuda