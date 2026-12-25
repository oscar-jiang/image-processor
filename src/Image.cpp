#include "Image.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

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
        if (x < 0 || y < 0 || channel < 0 || x >= width_ || y >= height_ || channel >= channels_)
        {
            throw std::out_of_range("the argument(s) are out of range");
        }
        int index = (y * width_ + x) * channels_ + channel;
        return this->pixels_.at(index);
    }

    const uint8_t& Image::at(int x, int y, int channel) const
    {
        if (x < 0 || y < 0 || x >= width_ || y >= height_ || channel >= channels_)
        {
            throw std::out_of_range("the argument(s) are out of range");
        }
        int index = (y * width_ + x) * channels_ + channel;
        return this->pixels_.at(index);
    }
}; // namespace img