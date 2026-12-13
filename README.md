# Providers
Signed builds of the native backends used by [Amuse](https://www.amuse-ai.com).

Each release has the backend packages for that Amuse version, taken from the official upstream releases:

- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [audio.cpp](https://github.com/0xShug0/audio.cpp)
- [vision.cpp](https://github.com/Acly/vision.cpp)
- [ncnn](https://github.com/Tencent/ncnn)
- [FastFlowLM](https://github.com/ROCm/FastFlowLM), for AMD Ryzen AI NPUs

The only changes from the upstream packages:

- DLLs that weren't signed are now code signed. DLLs the vendor already signed (NVIDIA, Microsoft, AMD) keep their own signature.
- Tools and development files Amuse doesn't use (.exe, .lib, headers, etc.) are removed.
- In the FastFlowLM package, the NPU kernels of models Amuse doesn't list are removed.

License files are included unchanged. Each project keeps its own license.

The [FastFlowLM](FastFlowLM) folder has the source of `flmapi.dll`, the interface Amuse uses to run FastFlowLM. It isn't in the backend package: the [TensorStack.FastFlowLM](https://www.nuget.org/packages/TensorStack.FastFlowLM) NuGet package contains it and adds it when the backend is installed.
