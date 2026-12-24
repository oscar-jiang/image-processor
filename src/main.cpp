#include "Image.hpp"
#include <iostream>

int main()
{
    img::Image image(2, 2, 3);

    // Set first pixel to red
    image.at(0, 0, 0) = 255;
    image.at(0, 0, 1) = 0;
    image.at(0, 0, 2) = 0;

    std::cout << static_cast<int>(image.at(0, 0, 0)) << std::endl;

    return 0;
}