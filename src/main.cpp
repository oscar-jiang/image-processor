#include "Image.hpp"
#include "ImageIO.hpp"
#include "adjustments.hpp"
#include "benchmark.hpp"
#include "cuda/grayscale.hpp"
#include "edge_detection.hpp"
#include "filters.hpp"
#include "grayscale.hpp"
#include <exception>
#include <iostream>

int main()
{
    // try
    // {
    //     img::verify_convolution();
    // }
    // catch (const std::exception& e)
    // {
    //     std::cerr << "Verification failed: " << e.what() << '\n';
    //     return 1;
    // }

    // return 0;

    img::Image yellow = img::io::load("images/input/solidYellowCurve.jpg");
    img::Image white = img::io::load("images/input/solidWhiteRight.jpg");
    img::Image white_canny = img::canny(white, 75.0, 150.0);
    img::Image yellow_canny = img::canny(yellow, 75.0, 150.0);
    img::io::save(yellow_canny, "images/output/solidYellowCurve_canny.png");
    img::io::save(white_canny, "images/output/solidWhiteRight_canny.png");
    return 0;
}

/*
    img::Image input = img::io::load("images/input/solidYellowCurve.jpg");
    img::Image cpu = img::grayscale(input);
    img::Image gpu = img::cuda::grayscale(input);
    img::io::save(cpu, "images/output/solidYellowCurve_cpu.png");
    img::io::save(gpu, "images/output/solidYellowCurve_gpu.png");
    return 0;

    img::Image yellow = img::io::load("images/input/solidYellowCurve.jpg");
    img::Image white = img::io::load("images/input/solidWhiteRight.jpg");
    img::Image white_canny = img::canny(white, 75.0, 150.0);
    img::Image yellow_canny = img::canny(yellow, 75.0, 150.0);
    img::io::save(yellow_canny, "images/output/solidYellowCurve_canny.png");
    img::io::save(white_canny, "images/output/solidWhiteRight_canny.png");
    return 0;
*/