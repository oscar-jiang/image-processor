#pragma once

#include "Image.hpp"
#include "roi.hpp"
#include <optional>
#include <vector>

namespace img
{
    struct LineSegment
    {
        Point start;
        Point end;
    };

    /**
     * @brief a line in hough space
     *
     * rho = x * cos(theta) + y * sin(theta)
     *
     * rho - where is this line in the image
     * theta - that is the angle of this line
     * votes - how many votes this line has received
     *
     */
    struct HoughLine
    {
        double rho;
        double theta;
        int votes;
    };

    /**
     * @brief a hough accumulator (the parameter space)
     *
     * MOTIVATION:
     * find the lines that intersect in the parameter space, the more lines that inersect, the most
     * votes the line has received. again the parameter space is a 2D space, where y is the
     * intersection of the line and x is the slope of the line.
     *
     * for each pixel in the edge dectected image, we at the slopes for that pixel and calculate the
     * intersection of the line and vote for that line (the hough line). then we increment the votes
     * in the hough accumulator for that line. when all the pixels are processed, we want to find
     * the a place on the grid where the most votes are compared to the neighbours. the slope and
     * intersection of the line are the values that are used to identify where that intersection is
     * in the parameter space. and then we can use those values to find that line in the original
     * image.
     *
     * that is for a slope and intersection but breaks for vertical lines. using the equation for a
     * line, recall rho = x * cos(theta) + y * sin(theta), we can create a similar parameter space
     * using rho (length) and theta (angle). this will produce a sinusodal curve in the parameter
     * space for each pixel and produces lines that could be on the original image. the voting
     * methods is the same as described above.
     *
     * this will be a flatten 2D array. rho may be negative, so we must offset rho values to be
     * positive for array indexing.
     *
     * in particular, let D = sqrt(width^2 + height^2) from pythagoras theorem, then rho will be in
     * the range [-D, D]. our image origin is at the top left (0,0) and the maximum range is to the
     * bottom right (width, height). theta can cause the trigonometric functions to be negative.
     *
     */
    struct HoughAccumulator
    {
        int rho_bins;
        int theta_bins;
        int rho_offset;

        std::vector<int> votes;
    };
    HoughAccumulator create_accumulator(int width, int height);

    /**
     * @brief look up table for sin and cos values for each theta
     *
     * motivation: if we have 100k edges then 100 000 * 180 = 18 000 000 calculation, we can
     * reduce this by using a look up table
     */
    struct HoughTrigTable
    {
        std::vector<double> sin_table;
        std::vector<double> cos_table;
    };
    HoughTrigTable create_trig_table(int theta_bins);
    void hough_vote(const Image& edges, HoughAccumulator& acc, const HoughTrigTable& table);

    /**
     * @brief gets the lines from the hough accumulator over the threshold
     *
     * @param acc the hough accumulator
     * @param vote_threshold the threshold for votes
     * @return std::vector<HoughLine> the lines that are over the threshold in descending order of
     * votes
     */
    std::vector<HoughLine> extract_lines(const HoughAccumulator& acc, int vote_threshold);

    /**
     *
     * @brief gets the lines that are not duplicates from the candidates
     *
     * @param candidates the candidate lines
     * @param rho_threshold the threshold for rho
     * @param theta_threshold the threshold for theta
     * @return std::vector<HoughLine> the lines that are not duplicates
     */
    std::vector<HoughLine> suppress_duplicate_lines(const std::vector<HoughLine>& candidates,
                                                    double rho_threshold, double theta_threshold);

    /**
     * @brief converts a hough line to a line segment in the image
     *
     * @param line the hough line
     * @param y_top the top y coordinate of the image
     * @param y_bottom the bottom y coordinate of the image
     * @return std::optional<LineSegment> the line segment in the image, or std::nullopt if the line
     * is vertical
     */
    std::optional<LineSegment> hough_to_segment(const HoughLine& line, int y_top, int y_bottom);
} // namespace img
