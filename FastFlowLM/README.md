# FastFlowLM shim

`flmapi.dll`: a C interface over the [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) engine for AMD XDNA2 NPUs, used in place of FastFlowLM's executable and HTTP server. The .NET side is in `TensorStack.FastFlowLM`.

What it gives a caller:

- **Chat**: `flm_chat_prefill` renders a conversation with the model's own chat template, prepares its images and audio and runs the part the context does not hold yet. The response is then generated a token at a time with `flm_decode`, which returns the logits, so the sampler and the output parsing are the caller's.
- **Context**: capacity, growth in place or by saved state (below), clear.
- **Speech recognition**: `flm_whisper_*` for Whisper models, `flm_transcribe` for models that transcribe speech themselves, whole clip or in steps with the text reported as it becomes final.
- **Raw tokens**: `flm_tokenize`, `flm_prefill` for callers that format prompts themselves (text only).

The shim is built against one FastFlowLM commit. It ships inside the `TensorStack.FastFlowLM` NuGet package, which installs that version of FastFlowLM and adds the shim to it. A shim and engine DLLs from different versions must not be mixed: the engine DLLs are prebuilt against FastFlowLM's `causal_lm` class, and a shim from another commit crashes on the first decode.

## Files

| Path | Contents |
|---|---|
| `flmapi.h` | the `flm_*` C surface |
| `flmapi.cpp` | its implementation over FastFlowLM's model frontends and engines |
| `inject.cmake` | adds the `flmapi` target to FastFlowLM's own CMake project, so no upstream file is edited |
| `build-shim.ps1` | configures, builds and stages `flmapi.dll` with the engine DLLs in `run\` |

## Build

Needs FastFlowLM's own build prerequisites (Visual Studio C++ workload, Rust, Boost and XRT headers under `C:\dev`).

1. Clone FastFlowLM into a `FastFlowLM\` folder here (ignored by git) and check out the tag `v1.0.16`.
2. Run `FastFlowLM\src\WinSetup.ps1 -InstallPrereqs -NoOgaHipep` once. With VS 2022's CMake 3.31 its Boost step fails on a backslash path; build `.github\windows-deps\boost_program_options` by hand with `-DBOOST_ROOT=C:/dev/boost_1_88_0` and copy the library to `C:\dev\boost_1_88_0\stage\lib`.
3. Run `build-shim.ps1`, or pass `-FastFlowLMRoot <path>` for a checkout elsewhere.

## Context resize

Two ways to make the context larger:

- **State transfer**: `flm_state_save`, `flm_engine_recreate`, `flm_state_load`. Works on every engine that can grow.
- **In place**: `flm_context_resize`. Much faster, but only some engines keep their rows; others crash or clear the context. The shim holds an allow list of the engines that were run and kept their rows, and refuses the rest. `flm_context_resize_supported` reports it.
