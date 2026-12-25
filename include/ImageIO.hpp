#pragma

#include "Image.hpp"
#include <string>

namespace img::io
{
    Image load(const std::string& path);

    void save(const Image& image, const std::string& path);
} // namespace img::io