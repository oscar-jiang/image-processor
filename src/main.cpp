#include "Image.hpp"
#include <cassert>

int main()
{
    img::Image image(1920, 1080, 3);

    assert(image.getWidth() == 1920);
    assert(image.getHeight() == 1080);
    assert(image.getChannels() == 3);

    assert(image.at(0, 0, 0) == 0);

    image.at(0, 0, 0) = 255;

    assert(image.at(0, 0, 0) == 255);

    return 0;
}