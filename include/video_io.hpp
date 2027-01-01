#pragma once

#include "Image.hpp"
#include "lane_detection.hpp"
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <string>

namespace img
{
    /**
     *
     * @brief stats to show the detection process on the video
     *
     */
    struct VideoProcessingStats
    {
        std::size_t frames_processed;
        double total_seconds;
        double average_frame_ms;
        double processing_fps;
    };

    /**
     * @brief converts an OpenCV Mat to an Image and vice versa
     *
     * motivation: allow conversion between OpenCV Matrices and the Image class
     *
     * ADAPTER PATTERN
     *
     */
    Image mat_to_image(const cv::Mat& frame);
    cv::Mat image_to_mat(const Image& image);

    /**
     *
     * @brief puts the detected lanes onto the video
     *
     * motivation: the ENTIRE point of the project
     *
     */
    VideoProcessingStats process_video(const std::string& input_path,
                                       const std::string& output_path,
                                       const LaneDetectionConfig& config);

} // namespace img