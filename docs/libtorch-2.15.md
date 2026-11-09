# LibTorch 2.15 update

The [upstream 2.15 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)
were checked against the C++ adapter and the existing Sputnik API. Relevant
changes include native MPS `take`/`put_`, CUDA 13.2.2 distributions, the macOS 15
MPS minimum, and C++20 build requirements. The rewritten NCCL default is selected
by upstream's Python initialization; this package constructs its C++ process
groups directly. Python import, compiler and checkpoint-allowlist changes do not
change Sputnik's C++ tensor serialization path.

Sputnik Torch 0.1.7 accepts LibTorch 2.15.0 and retains the 2.14 bootstrap path.
Linear indexing uses native MPS kernels on 2.15, with explicit bounds checks;
the 2.14 compatibility path remains available. Version and header checks stay in
the package. Homebrew shared libraries use optional manifest hashes, allowing
compatible rebuilds while fingerprinting the actual installation.

The macOS release contains all 15 source/bytecode/mixed, adapter and bundle
combinations. CUDA uses the official `2.15.0+cu132` C++ distribution and records
the maximum glibc requirement found in the packaged ELF files. It was exercised
on RTX 3090 and RTX 4090 with the R580 driver through CUDA minor compatibility.
Its artifact dependency `slowpilot/cudnn@9.26.0` supplies the complete cuDNN
9.26.0.51 engine libraries missing from the LibTorch archive. The existing native
provider contract combines these libraries with the bundled CUDA runtime.

MI50 uses matching AMD nightly host, gfx906 device and ROCm distributions dated
2026-11-06: `2.15.0+rocm10.3.0a20261106`. The package retains the vendor library
and `.kpack` layout itself. ROCm-specific loaders or archive handling are absent
from the VM. The hardware selector checks accessible AMD kernel devices; package
loading validates userspace dependencies. Tests cover all three MI50 cards,
including convolution gradients and FFT through Notebook's API.

See the [ROCm release evidence](evidence/2026-11-08/release-0.1.7-rocm.json)
for upstream hashes, published archive identity and the final server check.
