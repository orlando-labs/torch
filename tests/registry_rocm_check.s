from torch.tensor.factories import tensor, ones
from torch.nn.conv2d import Conv2d
from torch.backends import version, rocm_available?, cuda_device_count, synchronize
from torch.fft import rfft, irfft

raise ValueError("Expected LibTorch 2.15.0") unless version == "2.15.0"
raise ValueError("Expected three MI50 devices") unless rocm_available? and cuda_device_count == 3
3.times |index|:
  device = "cuda:" + index.str
  x = tensor([1.0, 2.0, 3.0], device:, requires_grad: true)
  loss = x.square.sum
  loss.backward!
  raise ValueError("forward or gradient") unless loss.item == 14.0 and x.grad.to_a == [2.0, 4.0, 6.0]
  matrix = tensor([[1.0, 2.0], [3.0, 4.0]], device:)
  product = matrix.matmul(tensor([[1.0], [2.0]], device:))
  raise ValueError("matrix product") unless product.to_a == [[5.0], [11.0]]
  layer = Conv2d(1, 1, 3, bias: false, device:)
  input = ones([1, 1, 5, 5], device:, requires_grad: true)
  output = layer.call(input)
  raise ValueError("convolution shape") unless output.shape == [1, 1, 3, 3]
  output.sum.backward!
  raise ValueError("convolution backward") unless input.grad.numel == 25 and layer.weight.grad.numel == 9
  signal = tensor([1.0, 2.0, 3.0, 4.0], device:)
  restored = irfft(rfft(signal), n: 4)
  raise ValueError("FFT roundtrip") unless (restored - signal).square.sum.item < 0.000000001
  synchronize
  print "PASS MI50 #{index} matmul convolution backward FFT"
message = "PASS ROCm LibTorch #{version} three-MI50 forward=14 gradient=[2,4,6] convolution=OK FFT=OK"
print message
message
