package torch.release_unfold_test

from torch.tensor.factories import tensor
from torch.backends import mps_available?, synchronize
from torch.nn.module_list import ModuleList
from torch.nn.module import Module

export main

def check(condition, message): raise ValueError(message) unless condition

class TransferProbe < Module:
  def init():
    _initialize_registry!
    @value = tensor([1.0])

  attr value

  def forward(x = null): @value

  def to!(device: "cpu", dtype: "same"):
    @value = @value.to(device:, dtype:)
    self

def main():
  check(mps_available?(), "real MPS is required")
  ["cpu", "mps"].each |device|:
    input = tensor([1.0, 2.0, 3.0, 4.0], device:, requires_grad: true)
    windows = input.unfold(0, 3, 1)
    check(windows.shape == [2, 3], "unfold shape")
    windows.sum.backward!
    expected = tensor([1.0, 2.0, 2.0, 1.0], device:)
    check((input.grad - expected).abs.sum.item == 0, "overlapping unfold backward")
    check(input.snapshot.unfold(0, 3, 1).readonly?, "protected unfold")
    layers = ModuleList([TransferProbe()])
    check(layers.to!(device:) == layers, "ModuleList.to! returns self")
    check(layers[0].value.device.to_str == device, "ModuleList delegates child transfer")
  synchronize()
  print "PASS packaged Torch CPU/MPS unfold, gradients, protected storage and ModuleList.to!"
  0
