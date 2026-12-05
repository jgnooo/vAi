cmake_minimum_required(VERSION 3.20)

project(viewer-da3)

# viewer-da3 — depth maps and point clouds in a window (-DEVA_ENABLE_WINDOW=ON) or a file
add_executable(${PROJECT_NAME}
    main.cpp
)

add_dependencies(${PROJECT_NAME} experimental-da3-shaders)
