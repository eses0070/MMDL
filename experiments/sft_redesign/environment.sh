# Source from the repository root.
export HF_HOME="$PWD/.sft-cache/hf" HF_HUB_CACHE="$PWD/.sft-cache/hf/hub"
export PYTHONPATH="$PWD/experiments/sft_redesign:$PWD/experiments/nowait/validation:$PWD/experiments/nowait/pilot:$PWD/code/MMDL-official-vllm"
export VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONHASHSEED=3407
export MMDL_REDESIGN_SFT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train_python=.sft-venv/bin/python
eval_python=.venv-vllm/bin/python
toolchain="$PWD/.sft-cache/vllm-toolchain/usr"
if [[ -x "$toolchain/bin/x86_64-linux-gnu-gcc-13" ]]; then
    export PATH="$toolchain/bin:$PATH"
    export LD_LIBRARY_PATH="$toolchain/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export CPATH="$toolchain/include/python3.12:$toolchain/include${CPATH:+:$CPATH}"
    export CC="$toolchain/bin/x86_64-linux-gnu-gcc-13" CXX="$toolchain/bin/x86_64-linux-gnu-g++-13"
fi
