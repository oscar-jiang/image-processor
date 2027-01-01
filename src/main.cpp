#include "Image.hpp"
#include "ImageIO.hpp"
#include "adjustments.hpp"
#include "benchmark.hpp"
#include "cuda/edge_detection.hpp"
#include "cuda/grayscale.hpp"
#include "drawing.hpp"
#include "edge_detection.hpp"
#include "filters.hpp"
#include "grayscale.hpp"
#include "lane_detection.hpp"
#include "video_io.hpp"
#include <exception>
#include <iostream>

int main()
{
    try
    {
        // img::benchmark_image_processing();

        img::LaneDetectionConfig config{};

        img::VideoProcessingStats stats =
            img::process_video("videos/input/solidYellowLeft.mp4",
                               "videos/output/solidYellowLeft_overlay.mp4", config);

        std::cout << "Video processing completed successfully.\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << "Video processing failed: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
/*

    try
    {
        img::Image input = img::io::load("images/input/solidWhiteRight.jpg");
        img::LaneDetectionConfig config;
        img::LaneBoundaries lanes = img::detect_lanes(input, config);
        if (lanes.left.has_value())
        {
            std::cout << "Left lane: (" << lanes.left->start.x << ", " << lanes.left->start.y
                      << ") to (" << lanes.left->end.x << ", " << lanes.left->end.y << ")\n";
        }
        if (lanes.right.has_value())
        {
            std::cout << "Right lane: (" << lanes.right->start.x << ", " << lanes.right->start.y
                      << ") to (" << lanes.right->end.x << ", " << lanes.right->end.y << ")\n";
        }
        img::Image overlay = img::draw_lane_overlay(input, lanes);
        img::io::save(overlay, "images/output/solidWhiteRight_overlay.jpg");
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }

    return 0;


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

    img::Image white_canny_cpu = img::canny(white, 75.0, 150.0);
    img::Image yellow_canny_cpu = img::canny(yellow, 75.0, 150.0);

    img::Image white_canny_gpu = img::cuda::canny(white, 75.0, 150.0);
    img::Image yellow_canny_gpu = img::cuda::canny(yellow, 75.0, 150.0);

    img::io::save(yellow_canny_gpu, "images/output/solidYellowCurve_canny_gpu.png");
    img::io::save(white_canny_gpu, "images/output/solidWhiteRight_canny_gpu.png");

    const auto yellow_result = img::compare_images(yellow_canny_cpu, yellow_canny_gpu);
    const auto white_result = img::compare_images(white_canny_cpu, white_canny_gpu);

    std::cout << "Yellow CPU vs GPU\n"
              << "Mismatches: " << yellow_result.mismatched_elements << '/'
              << yellow_result.total_elements << '\n'
              << "Max difference: " << yellow_result.max_difference << '\n'
              << "Mean absolute error: " << yellow_result.mean_absolute_error << '\n';

    std::cout << "White CPU vs GPU\n"
              << "Mismatches: " << white_result.mismatched_elements << '/'
              << white_result.total_elements << '\n'
              << "Max difference: " << white_result.max_difference << '\n'
              << "Mean absolute error: " << white_result.mean_absolute_error << '\n';

    return 0;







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