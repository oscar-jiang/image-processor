# Image Processor

Build with a C++17 compiler and CMake 3.16 or newer.

```sh
cmake -S . -B build
cmake --build build
```

## Formatting and static analysis

The optional targets use `clang-format` and `clang-tidy` from your PATH.
On Ubuntu 24.04, install them with `sudo apt install clang-format clang-tidy`.
Use LLVM 18 for consistent results.

Run these commands from the repository root after configuring the build.

| Command | Effect |
| --- | --- |
| `cmake --build build --target format-check` | Check formatting without editing files. |
| `cmake --build build --target format` | Apply `.clang-format` in place. |
| `cmake --build build --target tidy` | Run the Clang static analyzer, bug-prone code checks, and performance checks. |

Formatting covers C++ sources and headers under `src/`, `include/`, and
`tests/`. Both checks return a nonzero exit status on violations.

For `tidy`, use a Makefiles or Ninja generator so CMake produces
`build/compile_commands.json`. The target analyzes the executable's sources
and reports findings in included project headers. Add new implementation
files to `IMAGE_PROCESSOR_SOURCES` in `CMakeLists.txt` to build and analyze them.
