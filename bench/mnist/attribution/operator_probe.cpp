// Diagnostic only. An interval is bounded by consecutive top-level randperm
// calls on the same thread; the sampler draws exactly one order per epoch.
#include <ATen/record_function.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <time.h>
#include <pthread.h>

namespace {
using Clock = std::chrono::steady_clock;
using Nanoseconds = std::chrono::nanoseconds;
long long now() { return std::chrono::duration_cast<Nanoseconds>(Clock::now().time_since_epoch()).count(); }
long long cpu() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return t.tv_sec * 1000000000LL + t.tv_nsec;
}
struct Op { long long calls = 0, wall = 0, cpu = 0; };
struct Epoch {
  unsigned depth = 0, marker = 0;
  long long wall_start = 0, cpu_start = 0, op_start = 0, op_cpu = 0;
  std::map<std::string, Op> ops;
};
thread_local Epoch epoch;
std::unique_ptr<at::ObserverContext> enter(const at::RecordFunction &fn) {
  const char *name = fn.name();
  if (std::strncmp(name, "aten::", 6) || epoch.depth++ != 0) return nullptr;
  if (!std::strcmp(name, "aten::randperm")) {
    if (epoch.marker) {
      const long long wall = now() - epoch.wall_start, used = cpu() - epoch.cpu_start;
      uint64_t tid = 0;
      pthread_threadid_np(nullptr, &tid);
      std::fprintf(stderr, "EPOCH_ATEN %u %llu %lld %lld\n", epoch.marker,
                   static_cast<unsigned long long>(tid), wall, used);
      for (const auto &[op, stat] : epoch.ops)
        std::fprintf(stderr, "OP_ATEN %u %s %lld %lld %lld\n", epoch.marker,
                     op.c_str(), stat.calls, stat.wall, stat.cpu);
      epoch.ops.clear();
    }
    ++epoch.marker;
    epoch.wall_start = now(); epoch.cpu_start = cpu();
  }
  if (epoch.marker) { epoch.op_start = now(); epoch.op_cpu = cpu(); }
  return nullptr;
}
void leave(const at::RecordFunction &fn, at::ObserverContext *) {
  const char *name = fn.name();
  if (std::strncmp(name, "aten::", 6) || --epoch.depth != 0 || !epoch.marker) return;
  const auto used = cpu() - epoch.op_cpu, wall = now() - epoch.op_start;
  auto &op = epoch.ops[name]; ++op.calls; op.cpu += used; op.wall += wall;
}
struct Registration {
  Registration() { at::addGlobalCallback(at::RecordFunctionCallback(enter, leave).scopes({at::RecordScope::FUNCTION})); }
} registration;
} // namespace
