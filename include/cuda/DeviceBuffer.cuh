#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>
#include "limits"

namespace img::cuda
{
    /**
     * @brief A class representing a buffer on the GPU.
     *
     * we want to encapsulate the GPU memory management int a RAII class. this helps avoid memory
     * leaks such as dangling pointers, double frees, etc.
     *
     * @tparam T The type of the elements in the buffer.
     */
    template <typename T> class DeviceBuffer
    {
      public:
        explicit DeviceBuffer(std::size_t count)
        {
            this->count_ = count;
            this->ptr_ = nullptr;

            if (this->count_ == 0)
            {
                return;
            }

            if (this->count_ > std::numeric_limits<std::size_t>::max() / sizeof(T))
            {
                throw std::runtime_error("Allocation size overflow");
            }

            cudaError_t malloc_err = cudaMalloc(&this->ptr_, this->count_ * sizeof(T));

            if (malloc_err != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(malloc_err));
            }
        }

        ~DeviceBuffer()
        {
            cudaFree(this->ptr_);
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& other) noexcept
        {
            this->ptr_ = other.ptr_;
            this->count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }

        T* data() noexcept
        {
            return this->ptr_;
        }

        const T* data() const noexcept
        {
            return this->ptr_;
        }

        std::size_t size() const noexcept
        {
            return this->count_;
        }

        std::size_t size_bytes() const noexcept
        {
            return this->count_ * sizeof(T);
        }

        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
        {
            if (this == &other)
            {
                return *this;
            }
            cudaFree(this->ptr_);
            this->ptr_ = other.ptr_;
            this->count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
            return *this;
        }

        void copy_from_host(const T* src, std::size_t count)
        {
            if (count > this->count_)
            {
                throw std::invalid_argument("count exceeds maximum size");
            }
            if (count == 0)
            {
                return;
            }
            if (src == nullptr)
            {
                throw std::invalid_argument("src is null");
            }
            std::size_t num_bytes_to_copy = count * sizeof(T);
            cudaError_t memcpy_err =
                cudaMemcpy(this->ptr_, src, num_bytes_to_copy, cudaMemcpyHostToDevice);
            if (memcpy_err != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(memcpy_err));
            }
        }

        void copy_to_host(T* dst, std::size_t count) const
        {
            if (count > this->count_)
            {
                throw std::invalid_argument("count exceeds buffer capacity");
            }
            if (count == 0)
            {
                return;
            }
            if (dst == nullptr)
            {
                throw std::invalid_argument("dst is null");
            }
            std::size_t num_bytes_to_copy = count * sizeof(T);
            cudaError_t memcopy_err =
                cudaMemcpy(dst, this->ptr_, num_bytes_to_copy, cudaMemcpyDeviceToHost);
            if (memcopy_err != cudaSuccess)
            {
                throw std::runtime_error(cudaGetErrorString(memcopy_err));
            }
        }

      private:
        T* ptr_ = nullptr;
        std::size_t count_ = 0;
    };
} // namespace img::cuda

/*

    motivation to create this class,
    we would have to repeat the calculations for the grid, and threads
    the error handling, the memory allocations and frees for each of
    the functions that we want to use the GPU for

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
*/