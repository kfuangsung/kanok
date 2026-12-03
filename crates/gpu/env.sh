# Source this to build kanok-gpu from pip packages (see README.md).
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export CUDA_TOOLKIT_PATH="$site/nvidia/cu13"
export LIBCLANG_PATH="$site/clang/native"
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export CUTILE_TILEIRAS_PATH="$site/nvidia/cu13/bin/tileiras"
