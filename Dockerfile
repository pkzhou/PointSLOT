# PointSLOT (RAL 2023) - reproducible build + headless KITTI-tracking demo.
#
# Build (from the repo root):
#   docker build --progress=plain -t osrr/pkzhou__pointslot:demo .
#
# Run the demo (SLOT mode 4 = offline detections/associations from the KITTI
# tracking labels, stereo ORB-SLAM2 ego-motion + object tracking, no viewer).
# It downloads ~80 MB of KITTI tracking training sequence 0014 (left/right
# colour images, labels, calib, oxts; ranged reads from the official KITTI zips)
# plus the KITTI MOTS instance masks (22 MB zip) into the mounted /data folder
# on first use, then runs stereo_kitti and evaluates ego trajectory (ATE vs
# oxts GT) and object 3D positions (vs labels):
#   docker run --rm --name osrr_pointslot -e NVIDIA_VISIBLE_DEVICES=void \
#       -v <data>:/data osrr/pkzhou__pointslot:demo
#   -> prints "[demo] RESULT: PASS" plus trajectory / object-tracking stats.
# Other sequences: -e SEQ=0000 (any KITTI tracking training seq 0000-0020).
#
# The binary links libtorch 1.11 (cu113) and TensorRT 8.4 (YOLOv5 + DeepSORT
# online mode 3), but mode 4 does not use the GPU, so the demo runs CPU-only.
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git wget unzip pkg-config ca-certificates \
        libeigen3-dev libglew-dev libgl1-mesa-dev libegl1-mesa-dev libwayland-dev \
        libxkbcommon-dev wayland-protocols libgtk2.0-dev libavcodec-dev \
        libavformat-dev libswscale-dev libjpeg-dev libpng-dev libtiff-dev \
        python3 python3-pip python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# TensorRT 8.4 (repo vendors an empty TensorRT-8.4.0.6/ dir; 8.4.0 is not in the
# apt repo any more, 8.4.1 is the closest ABI-compatible release)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libnvinfer8=8.4.1-1+cuda11.6 libnvinfer-dev=8.4.1-1+cuda11.6 \
        libnvinfer-plugin8=8.4.1-1+cuda11.6 libnvonnxparsers8=8.4.1-1+cuda11.6 \
        libnvonnxparsers-dev=8.4.1-1+cuda11.6 libnvparsers8=8.4.1-1+cuda11.6 \
    && rm -rf /var/lib/apt/lists/*

# OpenCV 3.4 + contrib tracking (cv::TrackerCSRT, CV_LOAD_IMAGE_* constants)
RUN mkdir /tmp/cv && cd /tmp/cv \
    && wget -q https://github.com/opencv/opencv/archive/3.4.16.tar.gz -O cv.tgz \
    && wget -q https://github.com/opencv/opencv_contrib/archive/3.4.16.tar.gz -O cvc.tgz \
    && tar xzf cv.tgz && tar xzf cvc.tgz && mkdir build && cd build \
    && cmake ../opencv-3.4.16 -DCMAKE_BUILD_TYPE=Release \
        -DOPENCV_EXTRA_MODULES_PATH=/tmp/cv/opencv_contrib-3.4.16/modules \
        -DBUILD_LIST=core,imgproc,imgcodecs,highgui,features2d,calib3d,video,videoio,tracking,flann,ml,dnn,plot,datasets,text,photo,objdetect,shape,stitching,superres,videostab,xfeatures2d,ximgproc \
        -DWITH_CUDA=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
        -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF -DWITH_IPP=OFF \
    && make -j"$(nproc)" && make install && ldconfig && rm -rf /tmp/cv

# Pangolin v0.6 (ORB-SLAM2 era)
RUN git clone --depth 1 -b v0.6 https://github.com/stevenlovegrove/Pangolin.git /tmp/pangolin \
    && cd /tmp/pangolin && sed -i 's/#include <limits>/#include <limits>\n#include <stdexcept>/' include/pangolin/gl/colour.h \
    && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF \
    && make -j"$(nproc)" && make install && ldconfig && rm -rf /tmp/pangolin

# CMakeLists hard-codes EIGEN3_INCLUDE_DIR=/usr/local/include
RUN ln -s /usr/include/eigen3/Eigen /usr/local/include/Eigen \
    && ln -s /usr/include/eigen3/unsupported /usr/local/include/unsupported

RUN pip3 install --no-cache-dir remotezip==0.12.3

# Hard-coded paths in the sources (weights, test_tracking output) point to
# /home/zpk/SLOT/ORB_SLAM2, so the repo lives exactly there.
WORKDIR /home/zpk/SLOT/ORB_SLAM2
# libtorch 1.11.0 + cu113 (cxx11 ABI) expected in ./libtorch
RUN wget -q https://download.pytorch.org/libtorch/cu113/libtorch-cxx11-abi-shared-with-deps-1.11.0%2Bcu113.zip -O /tmp/lt.zip \
    && unzip -q /tmp/lt.zip -d /opt && rm /tmp/lt.zip

COPY . /home/zpk/SLOT/ORB_SLAM2
# -march=native enables AVX, so Eigen wants 32-byte aligned fixed-size members,
# but g2o::ObjectState (SE3Quat + Vector3d) lives in std::map nodes from
# std::allocator (16-byte aligned) -> segfault in MapObject::SetInFrameObjState.
# Capping Eigen's static alignment at 16 bytes everywhere fixes it without
# touching the sources.
ARG EIGEN_FLAGS="-DEIGEN_MAX_STATIC_ALIGN_BYTES=16"
RUN rm -rf libtorch && ln -s /opt/libtorch libtorch \
    && cd Thirdparty/DBoW2 && rm -rf build && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$EIGEN_FLAGS" && make -j"$(nproc)" \
    && cd ../../g2o && rm -rf build && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$EIGEN_FLAGS" && make -j"$(nproc)" \
    && cd /home/zpk/SLOT/ORB_SLAM2 && rm -rf build && mkdir build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="$EIGEN_FLAGS" && make -j"$(nproc)" \
    && ls -la /home/zpk/SLOT/ORB_SLAM2/Examples/Stereo/stereo_kitti \
    && ln -s /home/zpk/SLOT/ORB_SLAM2 /PointSLOT

ENV LD_LIBRARY_PATH=/home/zpk/SLOT/ORB_SLAM2/lib:/opt/libtorch/lib:${LD_LIBRARY_PATH}
CMD ["bash", "/home/zpk/SLOT/ORB_SLAM2/docker/run_demo.sh"]
