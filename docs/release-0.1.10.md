# Torch 0.1.10

- Requires Sputnik >=1.1.3 <2.0.0.
- Tensor construction preserves existing native cores without repeated generic
  conversions. `Tensor.unfold` preserves views, gradients and protected storage.
- `ModuleList.to!` forwards device/dtype transfer to its children.
- The macOS prebuilt variant separates its entry adapter from a shared native
  kernel provider. Dependent extensions share execution/tracing state and one
  LibTorch/OpenMP runtime; the entry adapter reexports kernels for full native.
- Verified LibTorch: 2.15.0, macOS 26+ arm64, CPU and real MPS with automatic CPU
  fallback disabled. VM and full native checks cover values, overlapping-view
  gradients, protected storage and container transfer.

Registry reference: `slowpilot/torch@0.1.10`. This release adds the macOS
prebuilt/source/runtime variant. Existing Linux builds remain at 0.1.9.
