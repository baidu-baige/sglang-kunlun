# syntax=docker/dockerfile:1
ARG GLM53_BASE_IMAGE=glm53-base:cp310
FROM ${GLM53_BASE_IMAGE} AS glm53
WORKDIR /workspace
# setuptools writes temporary build metadata; bind writes are discarded by BuildKit.
RUN --mount=type=bind,source=sglang-kunlun,target=/mnt/plugin,rw \
    --mount=type=bind,source=sglang,target=/mnt/artifacts \
    bash /mnt/plugin/dockerfile/install.sh /mnt/artifacts
ENV PATH=/root/miniconda/envs/python310_torch29_cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/xre/so:/usr/local/xccl/so:/usr/local/lib/:${LD_LIBRARY_PATH}
