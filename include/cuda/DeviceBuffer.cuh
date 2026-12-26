#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>

namespace img::cuda
{
    template <typename T> class DeviceBuffer
    {
      public:
        explicit DeviceBuffer(std::size_t count);

        ~DeviceBuffer() noexcept;

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& other) noexcept;
        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

        T* data();
        const T* data() const;

        std::size_t size() const;
        std::size_t size_bytes() const;

      private:
        T* data_ = nullptr;
        std::size_t count_ = 0;
    };
} // namespace img::cuda