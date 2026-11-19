package torch.mnist_vm_layer_costs

import torch
from torch.tensor.value import Tensor
from torch.backends import execution_batch

export main

class Layer:
  def call!(*inputs, **options): forward!(*inputs, **options)
  def forward!(*inputs, **options): forward(*inputs, **options)
  def forward(x): x

def main():
  execution_batch:
    layer = Layer()
    shape = [(1, 2)]
    source = torch.ones(1)
    core = source._core
    wrapped = null
    raw = null
    total = 0
    start = Time.monotonic
    30000.times |i|: total += layer.call!(i)
    forward_ns = (Time.monotonic - start).total_nanoseconds
    start = Time.monotonic
    30000.times:
      wrapped = Tensor(core)
    wrap_ns = (Time.monotonic - start).total_nanoseconds
    start = Time.monotonic
    3000.times:
      raw = Tensor(shape)
    raw_ns = (Time.monotonic - start).total_nanoseconds
    raise ValueError("invalid forward result") if total != 449985000
    raise ValueError("invalid tensor result") unless wrapped._identity == source._identity and raw.to_a == [[1, 2]]
    print "LAYER_COST #{Json.generate({forward_ns:, wrap_ns:, raw_ns:})}"
    0
