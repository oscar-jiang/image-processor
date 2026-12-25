#include "Image.hpp"
#include "ImageIO.hpp"
#include "adjustments.hpp"
#include "filters.hpp"
#include "grayscale.hpp"
#include <iostream>

int main()
{
    img::Image image = img::io::load("images/input/barn.png");

    std::cout << "Width: " << image.getWidth() << '\n';
    std::cout << "Height: " << image.getHeight() << '\n';
    std::cout << "Channels: " << image.getChannels() << '\n';

    img::Image box = image;
    img::Image gaussian = image;

    box = img::box_blur(box);
    gaussian = img::gaussian_blur(gaussian);

    img::io::save(box, "images/output/barn_box_blur_10.png");
    img::io::save(gaussian, "images/output/barn_gaussian_blur_10.png");

    return 0;
}