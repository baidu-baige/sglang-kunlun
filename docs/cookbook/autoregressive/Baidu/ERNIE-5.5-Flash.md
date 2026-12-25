# ERNIE-5.5-Flash (Kunlun)

## Overview

This page deploys **ERNIE-5.5-Flash-Preview-INT4** on **Kunlun (XPU)** with SGLang, served through the `sglang-kunlun` plugin stack (`SGLANG_PLATFORM=kunlun`). The checkpoint ships W4A8 weights; the recipes below cover prefill/decode (PD) disaggregation with DSpark speculative decoding and the MegaMoE all-to-all backend.

## Key Features

- PD Disaggregation
- DSpark
- MegaMoE
- Parallelism: TP / DP-Attention, MoE backend + EP

## Deployment

### 1. Model

Download from ModelScope: [baidu-aicapx/ERNIE-5.5-Flash-Preview-INT4](https://modelscope.cn/models/baidu-aicapx/ERNIE-5.5-Flash-Preview-INT4).

### 2. Docker image

```bash
# Download
wget https://aihc-private-hcd.cdn.bcebos.com/opensource/sglang-kunlun/ernie/images/sglang-kunlun-v1.0.0-ernie5.5.tar
# Load
docker load -i sglang-kunlun-v1.0.0-ernie5.5.tar
```

> **Note:** 
> - Use the `sglang` code bundled in the image at `/workspace/sglang`; it differs slightly from the upstream code at https://github.com/sgl-project/sglang.
>
> - For the versions of the other dependencies, refer to `dockerfile/Dockerfile`.

### 3. Start Server

When using prefix cache, remove `--disable-radix-cache`.

When EP balancing is not used, remove `--ep-num-redundant-experts 64  --ep-dispatch-algorithm dynamic  --init-expert-location "$expert_location"`

Prefill (`p.sh`):


```bash

#!/usr/bin/env bash
# EB5 PD-prefill 角色（disaggregation prefill），sglang 1.0 栈本机版：
# - 代码：/workspace/sglang-v1/sglang-kunlun（dev-kunlun-1.0-ernie-5.5）+ /workspace/sglang-v1/sglang（v1.0.0）

set -Eeuo pipefail

LOG_PATH=/workspace/prefill-v1/logs/eb5-prefill-v1-eager-c32k-$(date +%Y%m%d%H%M).log
HOST_IP=10.129.128.217
model_path=/home/models/ERNIE-5.5-Flash-Preview-INT4
DUAL_STREAM=${DUAL_STREAM:-1}
# EP 均衡：64 个冗余专家 + dynamic 分发 + 按专家负载固定放置，直接写在下方启动命令里（昆仑 hook 放开了 ernie55 的上游限制）
expert_location=/home/expert_location.json

# ===== 代码路径（插件必须在 sglang 前面）
export PYTHONPATH=/workspace/sglang-v1/sglang-kunlun:/workspace/sglang-v1/sglang/python:${PYTHONPATH:+:$PYTHONPATH}
export SGLANG_PLUGINS=kunlun,kunlun_hooks
export SGLANG_EXTERNAL_MODEL_PACKAGE=""
export SGLANG_PLATFORM=kunlun
export SGLANG_USE_XPU=1

# ===== 设备与平台
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_IS_FLASHINFER_AVAILABLE=False
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_SET_CPU_AFFINITY=1
export XMLIR_FORCE_USE_XPU_GRAPH=1
export XPU_USE_FAST_SWIGLU=1
export XMLIR_CUDNN_ENABLED=1
export XMLIR_ENABLE_FAST_FC=1
export CUDA_GRAPH_OPTIMIZE_STREAM=1
export HYDRAX_SKIP_PROTEUS_BOOTSTRAP=1
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export FORCE_NN_LINEAR=1
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0
# sglang 1.0 的 uvicorn worker（= --tokenizer-worker-num）经 sitecustomize 完整加载
# torch + 插件，启动超过默认 10s 会被健康检查反复杀掉重启
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=${SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT:-180}
export no_proxy=127.0.0.1,localhost
export NO_PROXY=127.0.0.1,localhost
unset XPU_DUMMY_EVENT

# ===== mHC / DSA 由昆仑 hook 接管
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_DISABLE_DSA_INDEXER_FUSION=1
export SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.05
export SGLANG_KUNLUN_DSV4_SPARSE_PREFILL=0

# ===== DSA 双流 / 默认 ctx：双流开时必须不设 DEFAULT_CTX（需要两个独立非默认 stream
if [ "$DUAL_STREAM" = "1" ]; then
  export XPU_DSA_USE_GATHER_MULTISTREAM=1
  unset XPU_USE_DEFAULT_CTX
  #使用双流时新增，为双流下发预留硬件队列
  export XPU_DUAL_LAUNCH_RESERVE_HWQ=${XPU_DUAL_LAUNCH_RESERVE_HWQ:-1}
else
  export XPU_DSA_USE_GATHER_MULTISTREAM=0
  export XPU_USE_DEFAULT_CTX=1
fi

# ===== 精度 / 量化
export EB5_INT8_DENSE=${EB5_INT8_DENSE:-t2}
export EB5_INT8_ONLINE=0
export SGLANG_FP16_LIMIT_IN_MOE=65504

# ===== 集合通信 / a2a（megamoe）
export BKCL_RDMA_VERBS=1
export BKCL_ENABLE_XDR=1
export BKCL_ENABLE_IBGDA=1
export BKCL_USE_PEERMEM_XDR=0
export BKCL_RDMA_NICS=eth1,eth1,eth2,eth2,eth3,eth3,eth4,eth4
export NCCL_IB_GID_INDEX=3
export XSHMEM_MODE=1
export XMLIR_USE_HYDRA_LINEAR=0
export BKCL_USE_RDMA=1
export BKCL_RING_OPT=1
export BKCL_USE_AR=1
export XSHMEM_QP_NUM_PER_RANK=32
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=4096
export XSHMEM_SYMMETRIC_SIZE=${XSHMEM_SYMMETRIC_SIZE:-17179869184}

# ===== PD 传输
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=360000
export MC_TCP_ENABLE_CONNECTION_POOL=true
export MOONCAKE_USE_RDMA=TRUE

export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export ERNIE55_MEGA_FP16_OUT=1

# 换集群先确认：有的环境必须用 mlx5_0
disaggregation_ib_device=$(ibdev2netdev | awk '$1 != "mlx5_0" && $NF == "(Up)" {print $1}' | paste -sd, -)
[ -n "$disaggregation_ib_device" ] || disaggregation_ib_device=mlx5_2,mlx5_3,mlx5_4,mlx5_5

mkdir -p "$(dirname -- "$LOG_PATH")"
echo "[p] host=$HOST_IP ib=$disaggregation_ib_device port=31100 boot=31500 prefill_graph=off chunk=32768(4096/rank) ep=on(64/dynamic) dual_stream=$DUAL_STREAM reserve_hwq=${XPU_DUAL_LAUNCH_RESERVE_HWQ:-unset} log=$LOG_PATH"

nohup python3 -u -m sglang.launch_server \
  --model-path $model_path \
  --served-model-name ernie55-w4a8 \
  --host $HOST_IP --port 31100 \
  --trust-remote-code \
  --dtype float16 --kv-cache-dtype fp16 \
  --context-length 524288 \
  --mem-fraction-static 0.6 \
  --chunked-prefill-size 32768 \
  --max-running-requests 64 \
  --attention-backend ernie55 \
  --tp 8 --ep 8 \
  --attn-dp-size 8 \
  --enable-dp-lm-head \
  --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK \
  --speculative-num-draft-tokens 5 \
  --speculative-dspark-block-size 4 \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 31500 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "$disaggregation_ib_device" \
  --enable-dp-attention-local-control-broadcast \
  --disable-overlap-schedule \
  --disable-custom-all-reduce \
  --load-balance-method round_robin \
  --reasoning-parser ernie55 --tool-call-parser ernie55 \
  --model-loader-extra-config '{"enable_multithread_load": "true","num_threads": 64}' \
  --enable-metrics --enable-cache-report \
  --watchdog-timeout 30000 \
  --page-size 256 \
  --swa-full-tokens-ratio 0.1 \
  --disable-decode-cuda-graph \
  --disable-radix-cache \
  --ep-num-redundant-experts 64 \
  --ep-dispatch-algorithm dynamic \
  --init-expert-location "$expert_location" \
  > "$LOG_PATH" 2>&1 &
echo "[p] pid=$!"
echo "[p] log=$LOG_PATH"
```

Decode (`d.sh`):

```bash
#!/usr/bin/env bash
# EB5 PD-decode 角色（disaggregation decode），本机适配版：
set -Eeuo pipefail

LOG_PATH=/workspace/logs_pd_decode/eb5-decode-$(date +%Y%m%d%H%M).log
HOST_IP=10.129.128.221
model_path=/home/models/ERNIE-5.5-Flash-Preview-INT4

# ===== 代码路径（插件必须在 sglang 前面）
export PYTHONPATH=/workspace/sglang-kunlun:/workspace/sglang/python:${PYTHONPATH:+:$PYTHONPATH}
export SGLANG_PLUGINS=kunlun,kunlun_hooks
export SGLANG_EXTERNAL_MODEL_PACKAGE=""
export SGLANG_PLATFORM=kunlun
export SGLANG_USE_XPU=1

# ===== 设备与平台
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_IS_FLASHINFER_AVAILABLE=False
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_SET_CPU_AFFINITY=1
export XMLIR_FORCE_USE_XPU_GRAPH=1
export XPU_USE_FAST_SWIGLU=1
export XPU_USE_DEFAULT_CTX=1
export XMLIR_CUDNN_ENABLED=1
export XMLIR_ENABLE_FAST_FC=1
export CUDA_GRAPH_OPTIMIZE_STREAM=1
export HYDRAX_SKIP_PROTEUS_BOOTSTRAP=1
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export FORCE_NN_LINEAR=1
export no_proxy=127.0.0.1,localhost
export NO_PROXY=127.0.0.1,localhost
# sglang 1.0 的 uvicorn worker 启动需完整加载 torch + 插件，默认 10s 健康检查会反复杀掉重启
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=${SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT:-180}

# ===== mHC / DSA 由昆仑 hook 接管
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_DISABLE_DSA_INDEXER_FUSION=1
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0

# ===== DSPARK（只有 D 侧有 draft worker）
# 真实 PD 服务不设置单压/模拟验收参数；draft 走实际推理路径。
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1

# ===== 精度 / 量化
export EB5_INT8_DENSE=1
export EB5_INT8_ONLINE=0
export SGLANG_FP16_LIMIT_IN_MOE=65504

# ===== 集合通信 / a2a（megamoe）
export BKCL_RDMA_VERBS=1
export BKCL_ENABLE_XDR=1
export BKCL_ENABLE_IBGDA=1
export BKCL_USE_PEERMEM_XDR=0
export BKCL_PROXY_THREAD_NUM=4
export BKCL_QPS_PER_CONNECTION=4
export BKCL_RING_BUFFER_SIZE=33554432
export BKCL_NORMAL_COMBINE_DEBUG=0
export BKCL_RDMA_NICS=eth1,eth1,eth2,eth2,eth3,eth3,eth4,eth4
export NCCL_IB_GID_INDEX=3
export CUDA_ENABLE_P2P_NO_UVA=1
export XSHMEM_MODE=1
export XMLIR_USE_HYDRA_LINEAR=0
export BKCL_USE_RDMA=1
export BKCL_RING_OPT=1
export BKCL_USE_AR=1
export XSHMEM_QP_NUM_PER_RANK=32
export XSHMEM_SYMMETRIC_SIZE=${XSHMEM_SYMMETRIC_SIZE:-1610612736}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=384
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=384

# ===== PD 传输
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=360000
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
export MC_TCP_ENABLE_CONNECTION_POOL=true
export MOONCAKE_USE_RDMA=TRUE
disaggregation_ib_device=$(ibdev2netdev | awk '$1 != "mlx5_0" && $NF == "(Up)" {print $1}' | paste -sd, -)
[ -n "$disaggregation_ib_device" ] || disaggregation_ib_device=mlx5_2,mlx5_3,mlx5_4,mlx5_5

mkdir -p "$(dirname -- "$LOG_PATH")"
echo "[d] host=$HOST_IP ib=$disaggregation_ib_device port=31200 boot=31500 graph=on dualstream=off log=$LOG_PATH"

export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export ERNIE55_MEGA_FP16_OUT=1
export ERNIE55_INDEXER_TOPK_CHUNK_ROWS=${ERNIE55_INDEXER_TOPK_CHUNK_ROWS:-160}
nohup python3 -u -m sglang.launch_server \
  --model-path $model_path \
  --served-model-name ernie55-w4a8 \
  --host $HOST_IP --port 31200 \
  --trust-remote-code \
  --dtype float16 --kv-cache-dtype fp16 \
  --context-length 524288 \
  --mem-fraction-static ${MEM:-0.91} \
  --max-running-requests 512 \
  --cuda-graph-max-bs-decode 64 \
  --attention-backend ernie55 \
  --tp 8 --ep 8 \
  --attn-dp-size 8 \
  --speculative-algorithm DSPARK \
  --speculative-num-draft-tokens 5 \
  --speculative-dspark-block-size 4 \
  --enable-dp-lm-head \
  --moe-a2a-backend megamoe \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port 31500 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "$disaggregation_ib_device" \
  --no-enable-tp-lm-head-all-to-all \
  --enable-dp-attention-local-control-broadcast \
  --disable-radix-cache \
  --disable-overlap-schedule \
  --disable-custom-all-reduce \
  --load-balance-method round_robin \
  --sleep-on-idle \
  --reasoning-parser ernie55 --tool-call-parser ernie55 \
  --model-loader-extra-config '{"enable_multithread_load": "true","num_threads": 64}' \
  --enable-metrics --enable-cache-report \
  --watchdog-timeout 30000 \
  --page-size 256 \
  --swa-full-tokens-ratio 0.1 \
  --tokenizer-worker-num 4 \
  ${SGLANG_EXTRA_ARGS:-} \
  > "$LOG_PATH" 2>&1 &
echo "[d] pid=$!"
```

Router (`router.sh`):

```bash
#!/bin/bash
# 启动 sglang PD router（PD 分离）
# 用法: bash /workspace/start_router.sh
# 日志: /workspace/pd_router/ernie-pd_router-<DATE>.log

set -u

DATE=$(date +%Y%m%d%H%M)

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

log_dir=./pd_router
mkdir -p $log_dir
log_path=$log_dir/ernie-pd_router-${DATE}.log

NO_PROXY=0.0.0.0,localhost,127.0.0.1
no_proxy=0.0.0.0,localhost,127.0.0.1
export NO_PROXY no_proxy

prefil_ip=10.129.128.217
decode_ip=10.129.128.221

# 本机是 10.129.128.221，原脚本的 10.129.128.219 在本机无法绑定
ROUTER_HOST=${ROUTER_HOST:-10.129.128.221}
ROUTER_PORT=${ROUTER_PORT:-8003}

nohup python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://${prefil_ip}:31100 31500 \
    --decode http://${decode_ip}:31200 \
    --health-check-timeout-secs 120 \
    --health-failure-threshold 10000 \
    --cb-failure-threshold 30000 \
    --cb-timeout-duration-secs 30000 \
    --request-timeout-secs 720000 \
    --host ${ROUTER_HOST} --port ${ROUTER_PORT} > $log_path 2>&1 &

router_pid=$!
echo "router started, pid=${router_pid}, log at ${log_path}"
```
