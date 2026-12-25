#include "ImageIO.hpp"

#include <stdexcept>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace img::io
{
    Image load(const std::string& path)
    {
        int width; 
        int height;
        int channels;
        unsigned char* pixels = stbi_load(path.c_str(), &width, &height, &channels, 0);
        if (pixels == nullptr) {
            throw std::runtime_error(
                std::string("Error loading file: ") + stbi_failure_reason()
            );
        }
        Image image(width, height, channels);
        std::size_t size = static_cast<std::size_t>(width) * height * channels;
        std::copy(pixels, pixels + size, image.data());
        stbi_image_free(pixels);
        return image;
    }

    void save(const Image& image, const std::string& path)
    {
        int width = image.getWidth();
        int height = image.getHeight();
        int channels = image.getChannels();
        const unsigned char* pixels = image.data();
        // calculate the row stride in bytes
        // stride = width * channel
        std::size_t row_stride = static_cast<std::size_t>(width) * (channels * sizeof(uint8_t));
        int result = stbi_write_png(
            path.c_str(),
            width,
            height,
            channels,
            pixels,
            row_stride
        );
        if (result == 0) {
            throw std::runtime_error("Failed to save image");
        }
    }
} // namespace img::io