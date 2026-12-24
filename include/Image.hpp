#pragma once

#include <cstdint>
#include <vector>

namespace img
{
    class Image
    {
      private:
        int width_;
        int height_;
        int channels_;
        std::vector<uint8_t> pixels_;

      public:
        // Constructors
        Image(int width, int height, int channels);

        // Getters
        int getWidth() const;
        int getHeight() const;
        int getChannels() const;

        // Access underlying pixel data
        uint8_t* data();
        const uint8_t* data() const;

        // Access an individual pixel value channel
        uint8_t& at(int x, int y, int channel);
        const uint8_t& at(int x, int y, int channel) const;
    };
} // namespace img
