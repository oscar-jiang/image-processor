#include "ImageIO.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace img::io
{
    Image load(const std::string& path)
    {
        // declate width, height, and channel variables

        // load image using stbi_load()

        // check whether loading failed

        // construct an Image object

        // copy the decoded pixels into the Image

        // release STB allocated memory safely

        // return the Image object
    }

    void save(const Image& image, const std::string& path)
    {
        // retrieve the image dimensions and channels

        // calculate the row stride in bytes

        // save the image using stbi_write_png()

        // check whether saving failed
    }
} // namespace img::io