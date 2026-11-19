// Load the same diagnostic marker used by the Python reference process.
#include "runtime/sputnik_ext.h"
#include <dlfcn.h>

extern "C" SputnikStatus amt_mnist_host_mark(SputnikCtx *cx, const SputnikValue *args,
                                           size_t argc, SputnikValue *out) {
  using Mark = void (*)(int);
  static const auto mark = reinterpret_cast<Mark>(dlsym(RTLD_DEFAULT, "mnist_host_mark"));
  int64_t phase;
  if (argc != 1 || !sputnik_as_int(cx, args[0], &phase))
    return sputnik_fault(cx, "ArgumentError", "expected a phase number");
  if (!mark) return sputnik_fault(cx, "RuntimeError", "MNIST host probe is not loaded");
  mark(static_cast<int>(phase));
  *out = sputnik_make_null(cx);
  return SPUTNIK_OK;
}
