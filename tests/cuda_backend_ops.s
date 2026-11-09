from torch.tensor.factories import tensor, ones
from torch.nn.conv2d import Conv2d
from torch.backends import version, cuda_available?, cuda_device_count, synchronize
from torch.fft import rfft, irfft

raise ValueError("CUDA unavailable") unless cuda_available?
cuda_device_count.times |index|:
  device = "cuda:" + index.str
  layer = Conv2d(1, 1, 3, bias: false, device:)
  input = ones([1, 1, 5, 5], device:, requires_grad: true)
  output = layer.call(input)
  raise ValueError("CUDA convolution shape") unless output.shape == [1, 1, 3, 3]
  output.sum.backward!
  raise ValueError("CUDA convolution backward") unless input.grad.numel == 25 and layer.weight.grad.numel == 9
  signal = tensor([1.0, 2.0, 3.0, 4.0], device:)
  restored = irfft(rfft(signal), n: 4)
  raise ValueError("CUDA FFT roundtrip") unless (restored - signal).square.sum.item < 0.000000001
  synchronize
  print "PASS CUDA LibTorch #{version} device=#{index} convolution=OK backward=OK FFT=OK"
"PASS CUDA backend operations"
