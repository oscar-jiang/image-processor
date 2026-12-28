#include "Image.hpp"
#include "DeviceBuffer.cuh"
#include <cstdint>

namespace img::cuda
{
    Image sobel(const Image& input);

    /**
     *
     * @brief hysteresis progagation kernel for the gpu. check the 8 neighbours of each pixel and
     * changes the weak to strong if any of the neighbours are strong.
     *
     * motivation to use atomic operation to avoid data race condition when multiple threas are
     * updating and reading the same pixel & using ping pong buffers to avoid that race condition.
     * the kernel will read from the current buffer and write to the next buffer. the iteration will
     * end when no more changes are made to the image
     *
     */
    void hysteresis(DeviceBuffer<std::uint8_t>& current, int width, int height);

    Image canny(const Image& input, double low_threshold, double high_threshold);
} // namespace img::cuda
