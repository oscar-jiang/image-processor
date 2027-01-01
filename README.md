# GPU Accelerated Lane Detection

I built this C++ and CUDA project that finds straight lane boundaries on road images and videos in real time. CUDA kernels are used to extract edges, then the CPU does the Hough transforms and finds the candidate lines. The detector selects up to one lane boundary per side and draw it on the original frame. OpenCV is used to handle the video encoding and decoding.

On my graphics card, the pipeline processed 681 frames of the 960x540 video in 20.20 seconds, which averages 33.71 fps on this 25 fps clip. I ran a benchmark on 4k images on the Gaussian blur that has a tiled shared memory approach on the GPU with the sequential CPU implementation and found a 29.87%. I measured the latency and found a reduction by 96.45% from the CPU to the GPU implementation.

Here is dashcam footage of the lane detection in action:
![Lane Detection GIF](videos/output/demo.gif)
[watch the full video lane detection video](videos/output/solidYellowLeft_overlay.mp4)