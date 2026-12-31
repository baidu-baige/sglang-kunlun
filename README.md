# GLM-5.3 on SGLang Kunlun

This branch runs GLM-5.3 with [SGLang](https://github.com/sgl-project/sglang)
v0.5.17 on Kunlun P800. The example uses two nodes with eight cards each:
one for Prefill and one for Decode. It supports W8A8 attention, W4A8 MegaMoE,
INT8 KV cache and NEXTN speculative decoding.

## Quick Start

Use the same [patched runtime](#build-the-runtime) on both nodes and a trusted
compressed-tensors checkpoint with NEXTN weights. The launcher enables
`--trust-remote-code`. Run the commands from this checkout on a trusted RDMA network.

**1. Configure both nodes.** Replace the checkpoint path and adapt the network
settings in the [launch example](examples/launch_glm53.sh) to each host.

```bash
source /root/miniconda/etc/profile.d/conda.sh
conda activate python310_torch29_cuda
export MODEL_PATH=/models/GLM-5.3-Attn-W8A8-MoE-W4A8-INT8-Dynamic
export IB_DEVICE=mlx5_0 BKCL_SOCKET_IFNAME=eth0 NCCL_IB_GID_INDEX=3
export BKCL_RDMA_NICS=eth1,eth1,eth2,eth2,eth3,eth3,eth4,eth4
```

**2. Start one worker per node** in the configured shells.

```bash
# Node A: Prefill
bash examples/launch_glm53.sh prefill
```

```bash
# Node B: Decode
bash examples/launch_glm53.sh decode
```

For optional [No Think chat support](examples/chat_template/README.md), append
`--chat-template /absolute/path/to/glm53-chat-template-nothink.jinja` to both commands.

**3. Start the router** in another terminal on node A using the same Conda
environment. Replace the example IPs. Both workers must return HTTP 200 before
the router starts.

```bash
export PREFILL_IP=192.0.2.10 DECODE_IP=192.0.2.11
curl -fsS "http://$PREFILL_IP:8000/health" &&
curl -fsS "http://$DECODE_IP:8000/health" &&
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill "http://$PREFILL_IP:8000" --decode "http://$DECODE_IP:8000" \
  --host "$PREFILL_IP" --port 8002
```

**4. Send a request** from a client. Replace the router IP with node A's address.
Check that `/workers` lists two healthy workers, then send a chat request.

```bash
export ROUTER=http://192.0.2.10:8002
curl -fsS "$ROUTER/workers"
curl -fsS "$ROUTER/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3","messages":[{"role":"user","content":"Hello!"}],"max_tokens":512}'
```

## Build the runtime

Use BuildKit and an Ubuntu 22.04 base image with the `python310_torch29_cuda`
Conda environment (Python 3.10, Torch 2.9.0), Git, curl and `libffi.so.7`.
Set `GLM53_BASE_IMAGE` to that image. In a dedicated build context, place this
checkout at `sglang-kunlun/` and supply two files under `sglang/`:

- `sglang-v0.5.17-src.tar.gz` — the pinned SGLang source archive at commit
  `29481685462732237d80d86076d6563e1f658102`.
- `sgl_kernel-0.3.21-cp39-abi3-linux_x86_64.whl` — the build with the CPython 3.10 extension.

Run from the context directory. The [installer](dockerfile/install.sh) downloads
missing SDKs and verifies their checksums. Access to the SDK hosting sites and
a Python package index is required.

```bash
bash sglang-kunlun/dockerfile/install.sh sglang --check-inputs
docker build --build-arg GLM53_BASE_IMAGE="${GLM53_BASE_IMAGE:?set the base image}" \
  -f sglang-kunlun/dockerfile/Dockerfile -t sglang-kunlun:glm53 .
```

[Changelog](CHANGELOG.md)
