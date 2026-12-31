#!/usr/bin/env bash
# GLM-5.3 only. Prefer local inputs and fetch missing SDK packages at build time.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
artifacts=$(realpath "${1:?expected SDK input directory}")
mode=${2:---install}
case "$mode" in
    --check-inputs|--fetch-only) ;;
    --install)
        [[ "$here" == /mnt/plugin/dockerfile && "$artifacts" == /mnt/artifacts ]] || {
            echo "Use the GLM-5.3 Docker build stage for installation" >&2
            exit 2
        }
        source /root/miniconda/etc/profile.d/conda.sh
        conda activate python310_torch29_cuda
        ;;
    *) exit 2 ;;
esac
set -u
if [[ "$mode" == --install ]]; then
    python3 -I -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "Expected CPython 3.10")'
fi
xpytorch=xpytorch-cp310-torch290-ubuntu2004-x64.run
kunlun=kunlun_ops-0.1.239+6fad3f1b-cp310-cp310-linux_x86_64.whl
xsg=xspeedgate_ops-1.8.1+54094a6.torch29-cp310-cp310-linux_x86_64.whl
kernel=sgl_kernel-0.3.21-cp39-abi3-linux_x86_64.whl
as_sdk=attentionstore_sdk-1.14.1+p-py310-none-linux_x86_64.whl
xre=xre-Linux-x86_64-cuda12-5.50.0.0.tar.gz
xccl=xccl_Linux_x86_64_cuda12.tar.gz
ep=deep_ep-cp310-cp310-linux_x86_64_cuda12.tar.gz
archive=sglang-v0.5.17-src.tar.gz
mla=flash_mla/20250529/output.tar.gz
mooncake=xmooncake/20250912_9/output.tar.gz
triton=xtriton/20250624/output.tar.gz

sdk=https://klx-sdk-release-public.su.bcebos.com
release=https://su.bcebos.com/v1/klx-sdk-release-public
declare -A sources=(
    ["$xpytorch"]="$sdk/guoxiaokang/publish/tmp0917/$xpytorch"
    ["$kunlun"]="$sdk/guoxiaokang/publish/tmp0922/${kunlun/+/%2B}"
    ["$xsg"]="https://aihc-private-hcd.bj.bcebos.com/xspeedgate_release/torch29/20261225_153938/$xsg"
    ["$as_sdk"]="https://cce-ai-datasets.bj.bcebos.com/hac-aiacc/as-sdk/$as_sdk"
    ["$xre"]="$sdk/xre/kl3-release/5.50.0.0/peermem/$xre"
    ["$xccl"]="$release/xccl/release/3.1.8.1/$xccl"
    ["$ep"]="$release/DS_PD/deepep/3.1.8.1/$ep"
    ["$mla"]="$release/DS_PD/$mla"
    ["$mooncake"]="$release/DS_PD/$mooncake"
    ["$triton"]="$release/DS_PD/$triton"
)
declare -A digests=(
    ["$archive"]=cda04fa0b97bba5633be6f70ddcaf4da1de16bc8d7a7e8ef34ad6465d8f10db7
    ["$xsg"]=aaee0df9488264978b50b9960fe3d965b6086abac51aadaa7ffb300e00400e34
    ["$kernel"]=2cc24fed8708557dc88d0addde8b226a87c337f7b8cd0636ce74831151786d57
    ["$xre"]=5f3be8798e9b8c7bfb0580e092f2c72edc9ade95b04027d4fa13619b8fcdd02b
    # Observed from the versioned SDK endpoints above. Review any republished builds.
    ["$xpytorch"]=e0336c6ea10699725760217a2bc5c252ec643dd74fa85a252fa3baa20223e9f6
    ["$kunlun"]=1188704fc2e18f7e78ef82d78530ac15a477489c875b899a6af06d88e451493a
    ["$as_sdk"]=1700d574bab07f7f8548272f2553e570b6240e643df159120f4e691231fa7d75
    ["$xccl"]=1d459f6689c3f040764c3c31c092e4f1534b03708900056989a526ec8e86c734
    ["$ep"]=410291845d2954671c52eff3a006a28102b88b996aca9f75a8912e9a07598603
    ["$mla"]=c8fb0b7db11eef6ab85d706e611a9cc503de18cc10c4bca2eddd92a0e78f4b29
    ["$mooncake"]=2a7b59e2a6975c4b10cf291ad8ede6a8d7abe6f7a51c2098d34f8315a5388be3
    ["$triton"]=f709950d26cf6946650ac2f2bfc5d67015873853d518b7c65c40a8e9e38d7134
)

verify_input() {
    local path=$1 name=$2
    [[ -f "$path" && -s "$path" ]] || { echo "Missing or empty input: $name" >&2; return 1; }
    printf '%s  %s\n' "${digests[$name]}" "$path" | sha256sum --check --strict -
}

download() (
    local name=$1 dest=$2 tmp
    mkdir -p "$(dirname "$dest")"
    tmp=$(mktemp "$dest.part.XXXXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    echo "Downloading $name"
    curl --proto '=https' --fail --location --silent --show-error --retry 3 \
        --connect-timeout 20 --max-time 1800 --output "$tmp" "${sources[$name]}"
    verify_input "$tmp" "$name"
    mv -T -- "$tmp" "$dest"
)

# Validate all local files before any network access. Never modify the Docker bind mount.
cache=$artifacts
if [[ "$mode" == --install ]]; then
    work=$(mktemp -d /tmp/glm53-sdk.XXXXXXXX)
    cache="$work/inputs"
elif [[ "$mode" == --fetch-only && -n "${3:-}" ]]; then
    cache=$(realpath "$3")
    mkdir -p "$cache"
fi
inputs=("$archive" "$kernel" "$xpytorch" "$kunlun" "$xsg" "$as_sdk" "$xre" "$xccl" "$ep" "$mla" "$mooncake" "$triton")
pending=()
for input in "${inputs[@]}"; do
    if [[ -e "$cache/$input" ]]; then
        verify_input "$cache/$input" "$input"
    elif [[ -e "$artifacts/$input" || -z "${sources[$input]:-}" ]]; then
        verify_input "$artifacts/$input" "$input"
        mkdir -p "$(dirname "$cache/$input")"
        if [[ "$mode" == --install ]]; then
            ln -s "$artifacts/$input" "$cache/$input"
        else
            cp -- "$artifacts/$input" "$cache/$input"
        fi
    else
        pending+=("$input")
        echo "Will fetch: $input"
    fi
done
[[ "$mode" != --check-inputs ]] || exit 0
for input in "${pending[@]}"; do
    download "$input" "$cache/$input"
done
[[ "$mode" == --install ]] || exit 0
artifacts=$cache

cd /workspace
python3 -I "$here/prepare_sglang.py" "$artifacts/$archive" /workspace/glm53
cd "$work"
bash "$artifacts/$xpytorch"
torch_version=$(python3 -I -c 'from importlib.metadata import version; print(version("torch"))')
[[ "${torch_version%%+*}" == 2.9.0 ]] || { echo "Unexpected torch: $torch_version" >&2; exit 1; }
export PIP_CONSTRAINT="$work/torch-constraint.txt"
printf 'torch==%s\n' "$torch_version" > "$PIP_CONSTRAINT"
pip_install() { python3 -m pip install --no-cache-dir "$@"; }

install_bundle() {
    local dir
    dir=$(mktemp -d "$work/bundle.XXXXXXXX")
    tar -xzf "$artifacts/$1" -C "$dir"
    local wheels=()
    mapfile -d '' -t wheels < <(find "$dir" -type f -name '*.whl' -print0)
    if (( ${#wheels[@]} != 1 )); then
        echo "Expected one wheel in $1, got ${#wheels[@]}" >&2
        exit 1
    fi
    pip_install --force-reinstall "${wheels[0]}"
}

install_bundle "$mla"
pip_install --force-reinstall "$artifacts/$kunlun"
install_bundle "$mooncake"
pip_install --force-reinstall "$artifacts/$kernel"
tar -xzf "$artifacts/$xre"
tar -xzf "$artifacts/$xccl"
runtime="$work/xre-Linux-x86_64-5.50.0.0"
for lib in libxpurt.so.2 libcudart.so.12 libxpuml.so.5.50.0.0 libxpucuda.so; do
    test -r "$runtime/so/$lib"
done
test -d "$work/xccl_Linux_x86_64/so"
ln -sfn libxpucuda.so "$runtime/so/libcuda.so"
ln -sfn libxpucuda.so "$runtime/so/libcuda.so.1"
for name in xre xccl; do
    if [[ -e /usr/local/$name || -L /usr/local/$name ]]; then
        mv -T "/usr/local/$name" "$work/original-$name"
    fi
done
mv -T "$runtime" /usr/local/xre
mv -T "$work/xccl_Linux_x86_64" /usr/local/xccl
pip_install portalocker==3.2.0
install_bundle "$ep"
pip_install --force-reinstall --no-deps "$artifacts/$xsg"

pip_install -r "$here/vendor/requirements.txt"
pip_install --no-deps timm==1.0.16 torch_memory_saver==0.0.9 flashinfer_python==0.6.12
export SGLANG_BUILD_RUST_EXTS=none
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.17 pip_install --no-deps /workspace/glm53/sglang/python
install_bundle "$triton"
pip_install --force-reinstall "$artifacts/$as_sdk"

site_dir=$(python3 -I -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
for lib in libapiinfer.so libinnerinfer.so; do
    test -r "$site_dir/kunlun_ops/$lib"
    ln -sfn "$site_dir/kunlun_ops/$lib" "$site_dir/torch_xmlir/$lib"
done
ffi=/lib/x86_64-linux-gnu/libffi.so.7.1.0
test -r "$ffi"
for lib in libffi.so.7 libffi.so; do
    ln -sfn "$ffi" "$CONDA_PREFIX/lib/$lib"
done
if [[ ! -r /usr/local/xre/so/libcudart.so.11.0 ]]; then
    compat="$site_dir/triton/backends/xpu/xpu4/so/libcudart.so.11.0"
    test -r "$compat"
    ln -sfn "$compat" /usr/local/xre/so/libcudart.so.11.0
fi
pip_install --no-deps "$here/.."
python3 -I "$here/check_glm53.py" "$torch_version"
cd /workspace
[[ "$work" =~ ^/tmp/glm53-sdk\.[a-zA-Z0-9]{8}$ ]] && rm -r -- "$work"
