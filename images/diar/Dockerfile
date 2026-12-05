# The upstream diar image ships a 15 kB libcuda.so.1 stub at
# /usr/lib/x86_64-linux-gnu/libcuda.so.1. With the NVIDIA container runtime the
# real driver is bind-mounted as libcuda.so.580.xxx and the runtime's ldconfig
# cannot replace the existing regular file, so the stub shadows the driver and
# CUDA initialisation fails ("driver version is insufficient for CUDA runtime
# version"). Removing the stub lets ldconfig create the real symlink at runtime.
FROM meetily/diar:dev
RUN rm -f /usr/lib/x86_64-linux-gnu/libcuda.so.1
