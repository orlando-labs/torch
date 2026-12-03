#include "runtime/sputnik_ext.h"
extern "C" SputnikStatus amt_tensor_construct(SputnikCtx *, const SputnikValue *, size_t, SputnikValue *);
// Keep the kernel dependency even when the linker eliminates unused libraries.
extern "C" __attribute__((used)) SputnikFreeFn torch_kernel_anchor() { return &amt_tensor_construct; }
