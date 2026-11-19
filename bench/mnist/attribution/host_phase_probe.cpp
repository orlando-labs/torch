// Optional macOS diagnostic. Sample the controlling thread without a device fence.
#include <ATen/record_function.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <pthread.h>
#include <time.h>

namespace {
constexpr int train_setup = 0;
constexpr int eval_setup = 8;
constexpr int phase_count = 13;
constexpr int stop = -1;
constexpr int calibrate = -2;
constexpr int tick = -3;
constexpr int dump = -4;
constexpr int guard_calibrate = -5;
constexpr int guard_begin_module = 20;
constexpr int guard_begin_batch_norm = 21;
constexpr int guard_end = 22;

long long wall_now() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

long long cpu_now() {
  timespec time{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
  return time.tv_sec * 1000000000LL + time.tv_nsec;
}

struct Phase {
  long long wall = 0, cpu = 0, aten_cpu = 0, item_wall = 0, item_cpu = 0;
  unsigned events = 0, aten_calls = 0, items = 0;
  long long guard_cpu = 0;
  unsigned guard_roots = 0, guard_modules = 0, guard_batch_norm = 0;
};
using Epoch = std::array<Phase, phase_count>;

struct Thread {
  int phase = stop;
  unsigned depth = 0;
  unsigned ticks = 0;
  unsigned guard_depth = 0;
  long long guard_start = 0, guard_calibration_start = 0;
  long long calibration_start = 0;
  long long wall_start = 0, cpu_start = 0, op_cpu_start = 0, item_wall_start = 0;
  bool item = false;
  Epoch current{};
  std::vector<Epoch> epochs;
};
thread_local Thread thread;

std::unique_ptr<at::ObserverContext> enter(const at::RecordFunction &fn) {
  if (thread.phase < 0 || std::strncmp(fn.name(), "aten::", 6) || thread.depth++ != 0)
    return nullptr;
  ++thread.current[thread.phase].aten_calls;
  thread.item = std::strcmp(fn.name(), "aten::item") == 0;
  if (thread.item) thread.item_wall_start = wall_now();
  thread.op_cpu_start = cpu_now();
  return nullptr;
}

void leave(const at::RecordFunction &fn, at::ObserverContext *) {
  if (thread.phase < 0 || std::strncmp(fn.name(), "aten::", 6) || --thread.depth != 0)
    return;
  auto &phase = thread.current[thread.phase];
  const auto used = cpu_now() - thread.op_cpu_start;
  phase.aten_cpu += used;
  if (thread.item) {
    ++phase.items;
    phase.item_wall += wall_now() - thread.item_wall_start;
    phase.item_cpu += used;
  }
}

struct Registration {
  Registration() {
    at::addGlobalCallback(
        at::RecordFunctionCallback(enter, leave).scopes({at::RecordScope::FUNCTION}));
  }
} registration;
} // namespace

extern "C" void mnist_host_mark(int next) {
  if (next >= guard_begin_module) {
    if (thread.phase < 0) return;
    auto &phase = thread.current[thread.phase];
    if (next == guard_end) {
      if (thread.guard_depth == 0) std::abort();
      if (--thread.guard_depth == 0) phase.guard_cpu += cpu_now() - thread.guard_start;
      return;
    }
    if (next == guard_begin_module) ++phase.guard_modules;
    else if (next == guard_begin_batch_norm) ++phase.guard_batch_norm;
    else std::abort();
    if (thread.guard_depth++ == 0) {
      ++phase.guard_roots;
      thread.guard_start = cpu_now();
    }
    return;
  }
  if (next == guard_calibrate) {
    // An isolated begin/end pair goes through the same bridge and CPU clock.
    thread.current = {};
    thread.phase = train_setup;
    thread.guard_calibration_start = cpu_now();
    return;
  }
  if (next == tick) {
    ++thread.ticks;
    return;
  }
  if (next == calibrate) {
    if (thread.guard_calibration_start) {
      std::fprintf(stderr, "STATEFUL_CAL %u %lld\n", thread.current[train_setup].guard_roots,
                   cpu_now() - thread.guard_calibration_start);
      thread.phase = stop;
    }
    thread.calibration_start = cpu_now();
    return;
  }
  if (next == dump) {
    const auto elapsed = cpu_now() - thread.calibration_start;
    uint64_t tid = 0;
    pthread_threadid_np(nullptr, &tid);
    std::fprintf(stderr, "HOST_CAL %llu %u %lld\n", static_cast<unsigned long long>(tid),
                 thread.ticks, elapsed);
    for (size_t i = 0; i < thread.epochs.size(); ++i) {
      for (int p = 0; p < phase_count; ++p) {
        const auto &v = thread.epochs[i][p];
        std::fprintf(stderr, "HOST_PHASE %zu %d %u %lld %lld %lld %u %u %lld %lld\n",
                     i + 1, p, v.events, v.wall, v.cpu, v.aten_cpu, v.aten_calls, v.items,
                     v.item_wall, v.item_cpu);
        if (v.guard_roots) {
          std::fprintf(stderr, "STATEFUL %zu %d %u %u %u %lld\n", i + 1, p,
                       v.guard_roots, v.guard_modules, v.guard_batch_norm, v.guard_cpu);
        }
      }
    }
    return;
  }

  // Ignore the per-batch marks on the restored checkpoint, which runs outside
  // the timed epochs. Only the benchmark driver can open a train/eval interval.
  const int previous = thread.phase;
  if (previous == stop && next != train_setup && next != eval_setup) return;
  if (thread.depth || thread.guard_depth || next < stop || next >= phase_count) std::abort();
  const auto cpu = cpu_now();
  const auto wall = wall_now();
  if (previous >= 0) {
    auto &phase = thread.current[previous];
    phase.cpu += cpu - thread.cpu_start;
    phase.wall += wall - thread.wall_start;
  }
  if (next == stop && previous >= eval_setup) thread.epochs.push_back(thread.current);
  if (next == train_setup) thread.current = {};
  if (next >= 0) ++thread.current[next].events;
  thread.phase = next;
  thread.wall_start = wall;
  thread.cpu_start = cpu;
}
