#include "Image.hpp"

namespace img
{
    constexpr std::uint8_t STRONG_EDGE = 255;
    constexpr std::uint8_t WEAK_EDGE = 75;
    constexpr std::uint8_t NON_EDGE = 0;

    struct gradient_map
    {
        int width;
        int height;
        std::vector<double> magnitude;
        std::vector<double> direction;
    };

    struct offset
    {
        int dx;
        int dy;
    };

    /**
     * @brief detects edges in an image using the Sobel operator
     *
     * @param input the input image
     * @return Image the output image with edges detected
     */
    Image sobel(const Image& input);

    /**
     * @brief computes the gradients of an image
     * @param input the input image
     * @return gradient_map the gradients of the image
     */
    gradient_map compute_gradients(const Image& input);

    /**
     * @brief performs non-maximum suppression on the gradients
     * @param gradients the input gradients
     * @return std::vector<double> the output image with non-maximum suppression applied
     */
    std::vector<double> non_maximum_suppression(const gradient_map& gradients);

    /**
     * @brief applies double thresholding to suppressed image to classify edges as strong weak or
     * not edges
     * @param suppressed the input suppressed image
     * @param width the width of the image
     * @param height the height of the image
     * @param low_threshold the low threshold value
     * @param high_threshold the high threshold value
     * @return Image the output image with edges classified as strong, weak, or not edges
     */
    Image double_threshold(const std::vector<double>& suppressed, int width, int height,
                           double low_threshold, double high_threshold);

    /**
     * @brief performs hysteresis on the thresholded image to connect weak edges to strong edges
     * @param thresholded the input thresholded image
     * @return Image the output image with weak edges connected to strong edges
     */
    Image hysteresis(const Image& thresholded);

    Image canny(const Image& input, double low_threshold, double high_threshold);
} // namespace img