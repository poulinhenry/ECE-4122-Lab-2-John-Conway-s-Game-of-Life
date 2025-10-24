# Minimum CMake version required
cmake_minimum_required(VERSION 3.10)

# Project name and version
project(Lab2 VERSION 1.0)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# Attempt to find OpenAL package
# find_package(OpenAL REQUIRED)
# find_package(SFML 2.5 REQUIRED COMPONENTS graphics window system)

# Add the include directories for OpenAL
# include_directories(${OPENAL_INCLUDE_DIR})

# Add source files
file(GLOB SOURCES ${PROJECT_SOURCE_DIR}/code/*.cpp)

# Add the executable
add_executable(Lab2
  code/main.cpp
)

# Add OpenMP
find_package(OpenMP REQUIRED)
target_link_libraries(Lab2 PRIVATE OpenMP::OpenMP_CXX)

include_directories(${PROJECT_SOURCE_DIR}/../SFML/include)

link_directories(${PROJECT_SOURCE_DIR}/../SFML/lib)

# Link the executable to the libraries in the lib directory
target_link_libraries(Lab2 PUBLIC sfml-graphics sfml-system sfml-window)# sfml-audio ${OPENAL_LIBRARY})

#file(COPY "${PROJECT_SOURCE_DIR}/graphics" DESTINATION "${COMMON_OUTPUT_DIR}/bin/")

