#include "video_io.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>

namespace img
{
    Image mat_to_image(const cv::Mat& frame)
    {
        if (frame.empty())
        {
            throw std::invalid_argument("Input frame is empty.");
        }

        if (frame.type() != CV_8UC3)
        {
            throw std::invalid_argument("Input frame must be of type CV_8UC3.");
        }

        int height = frame.rows;
        int width = frame.cols;

        Image output(width, height, 3);
        for (int y = 0; y < height; y++)
        {
            auto* row = frame.ptr<cv::Vec3b>(y);
            for (int x = 0; x < width; x++)
            {
                // BGR to RGB.
                const cv::Vec3b& pixel = row[x];

                output.at(x, y, 0) = pixel[2];
                output.at(x, y, 1) = pixel[1];
                output.at(x, y, 2) = pixel[0];
            }
        }
        return output;
    }

    cv::Mat image_to_mat(const Image& image)
    {
        if (image.getChannels() != 3)
        {
            throw std::invalid_argument("Input image must have three channels.");
        }

        const int width = image.getWidth();
        const int height = image.getHeight();
        cv::Mat frame(height, width, CV_8UC3);
        for (int y = 0; y < height; y++)
        {
            auto* row = frame.ptr<cv::Vec3b>(y);
            for (int x = 0; x < width; x++)
            {
                // RGB to BGR
                row[x][0] = image.at(x, y, 2);
                row[x][1] = image.at(x, y, 1);
                row[x][2] = image.at(x, y, 0);
            }
        }
        return frame;
    }

    VideoProcessingStats process_video(const std::string& input_path,
                                       const std::string& output_path,
                                       const LaneDetectionConfig& config)
    {
        cv::VideoCapture capture(input_path);

        if (!capture.isOpened())
        {
            throw std::runtime_error("Cannot open video successfully.");
        }

        int width = capture.get(cv::CAP_PROP_FRAME_WIDTH);
        int height = capture.get(cv::CAP_PROP_FRAME_HEIGHT);
        const double fps = capture.get(cv::CAP_PROP_FPS);
        int frame_count = capture.get(cv::CAP_PROP_FRAME_COUNT);
        if (width <= 0 || height <= 0 || !std::isfinite(fps) || fps <= 0)
        {
            throw std::runtime_error("Invalid width, height or fps");
        }
        int codec = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        cv::VideoWriter writer(output_path, codec, fps, cv::Size(width, height));
        if (!writer.isOpened())
        {
            throw std::runtime_error("Cannot open writer");
        }

        std::size_t frame_index = 0;
        cv::Mat frame;
        const auto start = std::chrono::steady_clock::now();
        while (capture.read(frame))
        {
            img::Image framed_image = mat_to_image(frame);
            // Apply lane detection to the frame
            img::LaneBoundaries detected_lanes = detect_lanes(framed_image, config);
            img::Image lanes_drawn = draw_lane_overlay(framed_image, detected_lanes);
            cv::Mat converted_frame = image_to_mat(lanes_drawn);
            writer.write(converted_frame);
            frame_index++;
            if (frame_index % 30 == 0)
            {
                std::cout << "Processed " << frame_index << "/" << frame_count << " frames\n";
            }
        }
        capture.release();
        writer.release();

        const auto elapsed = std::chrono::steady_clock::now() - start;
        VideoProcessingStats stats{};
        stats.frames_processed = frame_index;
        stats.total_seconds = std::chrono::duration<double>(elapsed).count();

        if (frame_index > 0 && stats.total_seconds > 0.0)
        {
            stats.average_frame_ms = stats.total_seconds * 1000.0 / frame_index;
            stats.processing_fps = frame_index / stats.total_seconds;
        }
        std::ostringstream summary;
        summary << "Video Processing Complete\n"
                << "-------------------------\n"
                << "Resolution:          " << width << 'x' << height << '\n'
                << "Source FPS:          " << fps << '\n'
                << "Frames processed:    " << stats.frames_processed << '\n'
                << std::fixed << std::setprecision(2)
                << "Total time:          " << stats.total_seconds << " s\n"
                << "Average frame time:  " << stats.average_frame_ms << " ms\n"
                << "Processing FPS:      " << stats.processing_fps << '\n';
        std::cout << summary.str();
        return stats;
    }
} // namespace img
