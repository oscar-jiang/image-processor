#include "Image.hpp"
#include "ImageIO.hpp"
#include "adjustments.hpp"
#include "edge_detection.hpp"
#include "filters.hpp"
#include "grayscale.hpp"
#include <iostream>

int main()
{
    img::Image image = img::io::load("images/input/solidYellowCurve.jpg");

    img::Image canny = img::canny(image, 75.0, 150.0);

    img::io::save(canny, "images/output/solidYellowCurve_canny.png");

    return 0;
}

/*
    img::Image image = img::io::load("images/input/barn.png");

    std::cout << "Width: " << image.getWidth() << '\n';
    std::cout << "Height: " << image.getHeight() << '\n';
    std::cout << "Channels: " << image.getChannels() << '\n';

    img::Image sobel = img::sobel(image);

    img::io::save(sobel, "images/output/barn_sobel.png");

*/