# Providers
Signed builds of the native backends used by [Amuse](https://www.amuse-ai.com).

Each release has the backend packages for that Amuse version, taken from the official upstream releases:

- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [audio.cpp](https://github.com/0xShug0/audio.cpp)
- [vision.cpp](https://github.com/Acly/vision.cpp)
- [ncnn](https://github.com/Tencent/ncnn)

The only changes from the upstream packages:

- DLLs that weren't signed are now code signed. DLLs the vendor already signed (NVIDIA, Microsoft) keep their own signature.
- Tools and development files Amuse doesn't use (.exe, .lib, headers, etc.) are removed.

License files are included unchanged. Each project keeps its own license.
