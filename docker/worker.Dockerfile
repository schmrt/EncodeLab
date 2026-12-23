# syntax=docker/dockerfile:1
#
# encodelab worker: HandBrakeCLI, ffmpeg with libvmaf (VMAF, CAMBI, PSNR),
# Google's reference ssimulacra2 tool, and the encodelab Python package.

ARG LIBJXL_REF=v0.11.1

# --- ssimulacra2, built from libjxl's devtools --------------------------------
FROM archlinux:base AS ssimulacra2
ARG LIBJXL_REF
RUN pacman -Syu --noconfirm --needed base-devel cmake ninja git libpng zlib \
    && pacman -Scc --noconfirm
RUN git clone --depth 1 --branch "${LIBJXL_REF}" --recurse-submodules --shallow-submodules \
        https://github.com/libjxl/libjxl.git /src/libjxl
RUN cmake -S /src/libjxl -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTING=OFF \
        -DJPEGXL_ENABLE_DEVTOOLS=ON \
        -DJPEGXL_ENABLE_TOOLS=ON \
        -DJPEGXL_ENABLE_BENCHMARK=OFF \
        -DJPEGXL_ENABLE_EXAMPLES=OFF \
        -DJPEGXL_ENABLE_MANPAGES=OFF \
        -DJPEGXL_ENABLE_DOXYGEN=OFF \
        -DJPEGXL_ENABLE_JNI=OFF \
        -DJPEGXL_ENABLE_SJPEG=OFF \
        -DJPEGXL_ENABLE_OPENEXR=OFF \
        -DJPEGXL_ENABLE_JPEGLI=OFF \
    && ninja -C /build ssimulacra2 \
    && install -Dm755 /build/tools/ssimulacra2 /out/ssimulacra2

# --- tools: everything the worker shells out to -------------------------------
FROM archlinux:base AS tools
ARG LIBJXL_REF
RUN pacman -Syu --noconfirm --needed \
        handbrake-cli ffmpeg vmaf mediainfo mkvtoolnix-cli libpng python uv \
        mesa libva-utils \
    && pacman -Scc --noconfirm
COPY --from=ssimulacra2 /out/ssimulacra2 /usr/local/bin/ssimulacra2
ENV ENCODELAB_SSIMULACRA2_VERSION="libjxl ${LIBJXL_REF}"

# --- worker: the Python package on top ----------------------------------------
FROM tools AS worker
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY tests /app/tests
COPY experiments/*.example.toml /app/experiments/
RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python /app pytest
WORKDIR /work
ENTRYPOINT ["encodelab"]
CMD ["--help"]
