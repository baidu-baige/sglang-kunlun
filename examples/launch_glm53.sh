#!/usr/bin/env bash
# Launch one GLM-5.3 worker in the activated Kunlun runtime.
set -eu
case "${1:-}" in
  prefill|decode) export PD_STAGE="$1" ;;
  *) echo "Usage: MODEL_PATH=/path/to/checkpoint bash $0 prefill|decode" >&2; exit 2 ;;
esac
shift
: "${MODEL_PATH:?Set MODEL_PATH to your trusted GLM-5.3 checkpoint}"
export MODEL_ID="${MODEL_ID:-GLM-5.3}"
export LD_LIBRARY_PATH="/usr/local/xre/so:${CONDA_PREFIX:?Activate the Kunlun environment}/xcudart/lib:/usr/local/xccl/so:/usr/local/lib:/usr/local/cuda-12.8:/usr/lib/x86_64-linux-gnu:/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset XPU_DUMMY_EVENT LD_PRELOAD XPU_EVENT_KL3_ENABLE DEEPEP_DISABLE_XLINK
unset EP_FAKE MC_FORCE_TCP
export XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES="$XPU_VISIBLE_DEVICES" CUDA_DEVICE_ORDER=OAM_ID
export SGLANG_PLATFORM=kunlun SGLANG_USE_XPU=1 XPU_USE_DEFAULT_CTX=1
export HYDRAX_SKIP_PROTEUS_BOOTSTRAP=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export SGLANG_IS_FLASHINFER_AVAILABLE=False SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_SET_CPU_AFFINITY=1 SGLANG_TOOL_STRICT_LEVEL=2
export XPUAPI_SDNN_BF16_ROUND_MODE=3 XMLIR_FORCE_USE_XPU_GRAPH=1
export CUDA_GRAPH_OPTIMIZE_STREAM=1 CUDA_ENABLE_P2P_NO_UVA=1

# Override the example network topology per host.
export BKCL_SOCKET_IFNAME="${BKCL_SOCKET_IFNAME:-eth0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export BKCL_RDMA_NICS="${BKCL_RDMA_NICS:-eth1,eth1,eth2,eth2,eth3,eth3,eth4,eth4}"
export BKCL_INFERENCE=1 BKCL_RDMA_VERBS=1 BKCL_ENABLE_IBGDA=1
export XSHMEM_MODE=1 MOONCAKE_USE_RDMA=TRUE
export SGLANG_MOONCAKE_SEND_AUX_TCP=TRUE MOONCAKE_SEND_RECV_TIMEOUT=10
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

export CUDA_DEVICE_MAX_CONNECTIONS=8 XPU_DUAL_LAUNCH_RESERVE_HWQ=1
export MEGAMOE_NATIVE_DUAL_LAUNCH=1 MEGAMOE_SINGLE_STREAM=0
export SGLANG_OPT_MEGA_MOE_BACKEND=cocopod
export SGLANG_OPT_USE_INT4_MEGA_MOE=1 SGLANG_OPT_USE_INT8_MEGA_MOE=1
export SGLANG_KUNLUN_GLM53_TORCH_SHIMS=1 SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_KUNLUN_GLM53_MOE_IMPL=native

args=(
  --model-path "$MODEL_PATH" --served-model-name "$MODEL_ID"
  --host 0.0.0.0 --port 8000 --trust-remote-code
  --tp-size 8 --ep-size 8 --moe-dense-tp-size 1
  --quantization compressed-tensors --dtype float16 --kv-cache-dtype int8
  --moe-a2a-backend deepep --load-balance-method round_robin
  --disaggregation-mode "$PD_STAGE" --disaggregation-bootstrap-port 8200
  --disaggregation-transfer-backend mooncake
  --disaggregation-ib-device "${IB_DEVICE:-mlx5_0}"
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-metrics
)

if [[ "$PD_STAGE" == prefill ]]; then
  export PD_SEPARATE_STAGE=prefill
  export SGLANG_PREP_IN_CUDA_GRAPH=False SGLANG_DISABLE_DSA_INDEXER_FUSION=1
  export BKCL_ENABLE_XDR=1 BKCL_DEEPEP_NORMAL_CLUSTER_NUM=8
  export XSHMEM_SYMMETRIC_SIZE=4294967296 XSHMEM_QP_NUM_PER_RANK=24
  export ENABLE_PREFILL_OVERLAP=1 ENABLE_MICRO_BATCH_OVERLAP=1
  export MOONCAKE_ASYNC_SEND=TRUE SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
  export SGLANG_KUNLUN_CP_DRAIN_SYNC=safe
  unset MEGAMOE_GRAPH_DUAL_STREAM
  export SGLANG_OPT_MEGA_MOE_MAX_TOKENS=2048 COCOPOD_SPARSE_ATTN_DUAL_STREAM=1
  export SGLANG_KUNLUN_GLM53_NATIVE_ROUTER_TRITON_KERNEL=0
  export SGLANG_KUNLUN_GLM53_ROUTER_RUNG=kunlun
  export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=0 SGLANG_HACK_FLASHMLA_BACKEND=kunlun
  export SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0
  export SGLANG_OPT_USE_FUSED_STORE_CACHE=0 SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0
  export SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
  export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
  export SGLANG_OPT_FP8_WO_A_GEMM=False SGLANG_FP8_PAGED_MQA_LOGITS_TORCH=True
  export SGLANG_OPT_USE_JIT_NORM=True
  args+=(
    --dp-size 1 --mem-fraction-static 0.78 --max-running-requests 32
    --max-prefill-tokens 65536 --chunked-prefill-size 16384
    --model-loader-extra-config '{"enable_multithread_load": "true", "num_threads": 64}'
    --collect-tokens-histogram --enable-cache-report
    --disable-shared-experts-fusion --deepep-mode normal
    --enable-prefill-cp --dsa-prefill-backend flashmla_sparse
    --cp-strategy interleave --disable-cuda-graph
  )
else
  export SGLANG_MAX_NEW_TOKENS_LIMIT=12288
  export BKCL_ENABLE_XDR=0 BKCL_FORCE_L3_RDMA=0
  export BKCL_FORCE_RDMA_NICS_ORDER="$BKCL_RDMA_NICS"
  export XSHMEM_SYMMETRIC_SIZE=2147483648 XSHMEM_QP_NUM_PER_RANK=32
  export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
  export SGLANG_DEEPEP_BF16_DISPATCH=1 MOONCAKE_ASYNC_SEND=FALSE
  export MEGAMOE_GRAPH_DUAL_STREAM=1 SGLANG_OPT_MEGA_MOE_MAX_TOKENS=128
  export SGLANG_KUNLUN_MLA_V_BMM=1 SGLANG_KUNLUN_DRAFT_GRAPH=chain
  export SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH=0
  args+=(
    --dp-size 8 --enable-dp-attention
    --deepep-mode low_latency --disaggregation-decode-extra-slots 64
    --mem-fraction-static 0.97 --max-running-requests 64
    --cuda-graph-backend-decode full --cuda-graph-max-bs 8
    --cuda-graph-bs 1 2 3 4 5 6 7 8
    --disable-prefill-cuda-graph --disable-radix-cache
    --enable-metrics-for-all-schedulers --decode-log-interval 1
    --speculative-algorithm NEXTN --speculative-num-steps 3
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
  )
fi
exec python3 -u -m sglang.launch_server "${args[@]}" "$@"
