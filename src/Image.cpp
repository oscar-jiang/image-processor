#include "Image.hpp"

namespace img
{
    Image::Image(int width, int height, int channels)
        : width_(width),
          height_(height),
          channels_(channels),
          pixels_(width * height * channels, 0)
    {
    }

    int Image::getWidth() const
    {
        return width_;
    }

    int Image::getHeight() const
    {
        return height_;
    }

    int Image::getChannels() const
    {
        return channels_;
    }

    uint8_t* Image::data()
    {
        return pixels_.data();
    }

    const uint8_t* Image::data() const
    {
        return pixels_.data();
    }

    uint8_t& Image::at(int x, int y, int channel)
    {
        // TODO: Validate coordinates and channel.
        // TODO: Calculate the flattened index.
        // TODO: Return a reference to the element.
    }

    const uint8_t& Image::at(int x, int y, int channel) const
    {
        // TODO: Validate coordinates and channel.
        // TODO: Calculate the flattened index.
        // TODO: Return a read-only reference to the element.
    }
}; // namespace img