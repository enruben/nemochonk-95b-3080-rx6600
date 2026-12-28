# Compilar el motor (CUDA + Vulkan) en este equipo
El toolkit CUDA no está en el sistema: vive en ~/.local/opt/llama-toolchain/root (no borrar).
```bash
T=$HOME/.local/opt/llama-toolchain/root; export PATH=$T/opt/cuda/bin:$PATH
cd $HOME/src/llama.cpp-nemo       # worktree de NemoChonk, rama nemochonk-opt (desde be178c4 de qwen4-opt). ~/src/llama.cpp y ~/src/llama.cpp-opt: NO tocar
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DCUDAToolkit_ROOT=$T/opt/cuda -DCMAKE_CUDA_COMPILER=$T/opt/cuda/bin/nvcc -DVulkan_INCLUDE_DIR=$T/usr/include \
  -DCMAKE_CUDA_FLAGS="-I$T/usr/include/cccl" -DCMAKE_CXX_FLAGS="-isystem $T/usr/include" \
  -DCMAKE_BUILD_RPATH="$T/opt/cuda/lib64" -DCMAKE_INSTALL_RPATH="$T/opt/cuda/lib64"
make -C build -j22 llama-server      # ~7 min la primera vez
```
