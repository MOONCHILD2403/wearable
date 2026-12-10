# Reproducible Zephyr build environment. SDK, CMake, Ninja, west and the ARM
# GNU toolchain are supplied by this immutable image digest.
FROM zephyrprojectrtos/zephyr-build:v0.29.2-amd64@sha256:50ce3376451c0d2fd7944de580381908af9502a606db37030ac2b129c85e73fc

WORKDIR /opt/zephyr-workspace
COPY virtual-watch/west.yml /opt/zephyr-workspace/virtual-watch/west.yml
RUN west init -l virtual-watch \
    && west update \
    && west zephyr-export \
    && git config --global advice.detachedHead false

WORKDIR /workspace
CMD ["west", "build", "-p", "always", "-b", "nrf52840dk/nrf52840", "virtual-watch/firmware", "-d", "virtual-watch/firmware/build"]
