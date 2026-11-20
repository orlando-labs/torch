package torch.materialization_test

import torch
from torch.checks import check
from torch.random.core import make as generator_core

export main

def run(device):
  nested = torch.Tensor([(1, 2), (3, 4)])
  check(nested.to_a == [[1, 2], [3, 4]], "nested raw constructor data")
  protected = nested.snapshot
  alias = torch.Tensor(protected._core)
  check(alias.readonly? and alias._identity == protected._identity, "wrapping preserves the original resource")
  leaf = torch.tensor([2.0, -3.0], device:, requires_grad: true)
  result = leaf.square
  rewrapped = torch.Tensor(result._core)
  rewrapped.sum.backward!
  check(not rewrapped.leaf? and leaf.grad.to_a == [4.0, -6.0],
    "wrapping preserves the original autograd graph")
  wrong_tag = false
  try:
    torch.Tensor(generator_core(7))
  rescue TypeError:
    wrong_tag = true
  check(wrong_tag, "constructing from a different native resource raises immediately")
  released = torch.zeros(1, device:)._core
  released.destroy!
  closed = false
  try:
    torch.Tensor(released)
  rescue LifetimeError:
    closed = true
  check(closed, "constructing from a destroyed resource raises immediately")
  constructed = torch.Tensor((2, 4))
  check(constructed.shape == [2] and constructed.to_a == [2, 4],
    "Tensor constructor accepts tuple data")
  check(torch.zeros(5, device:).shape == [5], "integer factory size")
  ones = torch.ones(2, 3, device:, requires_grad: true)
  check(ones.device.type == device and ones.shape == [2, 3] and ones.leaf?,
    "ones preserves device, positional dimensions and leaf status")
  ones.square.sum.backward!
  check(ones.grad.to_a == [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]],
    "ones values and autograd")
  high_rank_shape = Array.filled(64, 1)
  high_rank_zero = torch.zeros(high_rank_shape, dtype: "int64", device:)
  high_rank_one = torch.ones(high_rank_shape, dtype: "int64", device:)
  check(high_rank_zero.shape == high_rank_shape and high_rank_one.shape == high_rank_shape,
    "constant factories preserve high-rank shapes")
  check(high_rank_zero.device.type == device and high_rank_one.device.type == device and
      high_rank_zero.reshape(1).item == 0 and high_rank_one.reshape(1).item == 1,
    "high-rank constant factories preserve placement and values")
  check(torch.full(3, 7, device:).to_a == [7, 7, 7], "integer full size")
  check(torch.rand(3, seed: 7, device:).shape == [3], "integer random size")
  check(torch.ones([2, 3], device:).reshape(6).shape == [6], "integer reshape size")
  matrix = torch.tensor([[1, 200], [-30, 4]], device:).transpose(0, 1)
  preview_device = if device == "mps" then "mps:0" else device
  check(matrix.inspect == "<Tensor shape=[2, 2] dtype=int64 device=#{preview_device}\n  values=[[  1, -30],\n          [200,   4]]>",
    "preview aligns columns in a strided view")
  check(torch.arange(1000, device:).inspect ==
    "<Tensor shape=[1000] dtype=int64 device=#{preview_device} values=[0, 1, 2, 3, …, 996, 997, 998, 999]>",
    "preview samples both ends of a large tensor")
  check(torch.zeros(0, device:).inspect ==
    "<Tensor shape=[0] dtype=float32 device=#{preview_device} values=[]>", "empty tensor preview")
  names = ["bool", "uint8", "int8", "int16", "int32", "int64",
    "float16", "bfloat16", "float32"]
  names.push!("float64") if device == "cpu"
  names.each |dtype|:
    data = if dtype == "bool" then [[true, false, true], [false, true, false]] else [[1, 2, 3], [4, 5, 6]]
    x = torch.tensor(data, dtype:, device:)
    check(x.to_a == data, "#{dtype} contiguous materialization")
    expected = if dtype == "bool" then [[false, true], [true, false]] else [[2, 5], [3, 6]]
    view = x.transpose(0, 1).narrow(0, 1, 2)
    check(view.to_a == expected, "#{dtype} strided materialization with storage offset")
    scalar = if dtype == "bool" then true else 3
    check(torch.tensor(scalar, dtype:, device:).to_a == scalar, "#{dtype} scalar materialization")
    check(torch.zeros([2, 0, 3], dtype:, device:).to_a == [[], []], "#{dtype} nested empty dimensions")
    check(torch.zeros([0, 2], dtype:, device:).to_a == [], "#{dtype} empty leading dimension")
    value = x.to_a[0][0]
    if dtype == "bool":
      check(Bool === value, "bool remains Bool")
    else if dtype in ["float16", "bfloat16", "float32", "float64"]:
      check(Float === value, "#{dtype} remains Float")
    else:
      check(Int === value, "#{dtype} remains Int")
  large = [9007199254740993, -9007199254740993, 9223372036854775807]
  check(torch.tensor(large, dtype: "int64", device:).to_a == large,
    "int64 materialization preserves values beyond exact double precision")
  check(torch.tensor([0.5, -1.25], dtype: "float64").to_a == [0.5, -1.25],
    "fractional double materialization")
  print "PASS tensor materialization on #{device}"
  0

def main():
  parser = ArgParser(name: "Tensor materialization checks")
  parser.arg("--device", choices: ["cpu", "mps"], default: "cpu")
  run(parser.parse_or_raise["device"])
