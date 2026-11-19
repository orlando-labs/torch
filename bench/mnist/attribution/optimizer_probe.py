"""Isolate the two packed AdamW policy choices on actual MNIST parameter shapes."""
import argparse
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_mnist import PackedAdamW, SmallResNet, synchronize


def moments(opt, gradient):
    opt.first = opt.first * 0.9 + gradient * (1 - 0.9)
    opt.second = opt.second * 0.999 + gradient.square() * (1 - 0.999)
    first = opt.first / (1 - 0.9 ** opt.steps)
    second = opt.second / (1 - 0.999 ** opt.steps)
    return first / (second.sqrt() + 1e-8) * opt.lr


def list_moments(opt, gradient):
    g = [gradient]
    opt.first = torch._foreach_add(torch._foreach_mul([opt.first], 0.9),
                                   torch._foreach_mul(g, 1 - 0.9))[0]
    opt.second = torch._foreach_add(torch._foreach_mul([opt.second], 0.999),
                                    torch._foreach_mul(torch._foreach_pow(g, 2), 1 - 0.999))[0]
    first = torch._foreach_div([opt.first], 1 - 0.9 ** opt.steps)
    second = torch._foreach_div([opt.second], 1 - 0.999 ** opt.steps)
    denom = torch._foreach_add(torch._foreach_sqrt(second), 1e-8)
    return torch._foreach_mul(torch._foreach_div(first, denom), opt.lr)[0]


def split(update, sizes, shapes):
    return [piece.reshape(shape) for piece, shape in zip(update.split(sizes), shapes)]


def narrow(update, sizes, shapes):
    result = []
    offset = 0
    for size, shape in zip(sizes, shapes):
        result.append(update.narrow(0, offset, size).view(shape))
        offset += size
    return result


CASES = {'tensor-split': (moments, split), 'tensor-narrow': (moments, narrow),
         'foreach-split': (list_moments, split), 'foreach-narrow': (list_moments, narrow)}


@torch.no_grad()
def run(template, grads, device, key, steps):
    params = [p.clone() for p in template]
    opt = PackedAdamW(params)
    compute, unpack = CASES[key]
    for p, grad in zip(params, grads):
        p.grad = grad

    def step():
        gradient = [p.grad for p in params]
        torch._foreach_mul_(params, 1 - opt.lr * opt.weight_decay)
        g = torch.cat([v.reshape(-1) for v in gradient])
        opt.steps += 1
        update = compute(opt, g)
        torch._foreach_sub_(params, unpack(update, opt.sizes, opt.shapes))
        synchronize(device)

    for _ in range(4):
        step()
    start = perf_counter_ns()
    for _ in range(steps):
        step()
    elapsed = perf_counter_ns() - start
    state = torch.cat([p.reshape(-1) for p in [*params, opt.first, opt.second]]).cpu()
    return elapsed / steps / 1000, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=['cpu', 'mps'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output file')
    torch.set_num_threads(4)
    model = SmallResNet(seed=7, device=args.device)
    params = list(model.parameters())
    rng = torch.Generator().manual_seed(7)
    grads = [torch.randn(p.shape, generator=rng, dtype=p.dtype).to(args.device) for p in params]
    assert len(params) == 20 and sum(p.numel() for p in params) == 19706
    ref = None
    rows = []
    for i in range(-1, 8):
        order = list(CASES)
        random.Random(201119 + i // 2).shuffle(order)
        if i % 2:
            order.reverse()
        times = {}
        for key in order:
            times[key], state = run(params, grads, args.device, key, 64)
            if ref is None:
                ref = state
            torch.testing.assert_close(state, ref, rtol=1e-5, atol=1e-6)
        if i >= 0:
            rows.append(dict(round=i, order=order, us_per_step=times))
    args.output.write_text(json.dumps(dict(device=args.device, steps=64, warmup_steps=4,
                                           threads=torch.get_num_threads(), rounds=rows), indent=1) + '\n')


if __name__ == '__main__':
    main()
