#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace img::cuda
{
    /**
     * @brief check the result of a CUDA API call and throws and exception if failed
     *
     * motivation: look at DeviceBuffer.cuh, the previous grayscale function shows that it makes the
     * code harder to read with the error checking code all over the place. this makes it easier to
     * read and maintain the code.
     *
     * @param error The CUDA error code to check.
     * @param operation The name of the operation that was performed.
     */
    inline void check_cuda(cudaError_t error, const char* operation)
    {
        if (error != cudaSuccess)
        {
            std::string message = std::string(operation) + " failed: " + cudaGetErrorString(error);

            throw std::runtime_error(message);
        }
    }
} // namespace img::cuda