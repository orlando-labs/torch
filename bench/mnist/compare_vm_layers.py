"""Compare VM forwarding and Tensor construction independently on the stock MNIST loop."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys

from run import ROOT, command_result, parse_sample, validate_samples


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-vm', required=True, type=Path)
    parser.add_argument('--before-manifest', required=True, type=Path)
    parser.add_argument('--vm', type=Path, default=ROOT.parent / 'sputnik-lang/build/sputnik')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'build/torch.mnist_benchmark.build.json')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--device', choices=['cpu', 'mps'], required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--first-round', type=int, default=0,
                        help='continue the balanced order in a separate output directory')
    parser.add_argument('--train-limit', type=int, default=2048)
    parser.add_argument('--test-limit', type=int, default=512)
    parser.add_argument('--observer', type=Path, help='macOS ATen diagnostic dylib')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.python = shutil.which(args.python)
    if args.python is None:
        parser.error('Python reference interpreter not found')
    if args.rounds < 1 or args.epochs < (3 if args.observer else 1):
        parser.error('supply positive rounds and enough epochs for the requested measurement')
    if args.first_round < 0:
        parser.error('first measured round must be nonnegative')
    if not (1 <= args.train_limit <= 60000 and 1 <= args.test_limit <= 10000):
        parser.error('split size exceeds MNIST bounds')
    args.output.mkdir(parents=True, exist_ok=False)
    args.seed, args.threads, args.batch_size = 7, 4, 32
    item_reads = ((args.train_limit + args.batch_size - 1) // args.batch_size
                  + 2 * ((args.test_limit + args.batch_size - 1) // args.batch_size))
    args.profile, args.execution_scope = False, 'run'
    args.accuracy_atol, args.loss_atol = 0, 1e-5

    def vm_command(cli, manifest):
        return [cli.resolve(), 'run', manifest.resolve(), '--grant', 'ffi', '--grant', 'fs.read', '--']

    commands = {'base': vm_command(args.before_vm, args.before_manifest),
                'forward': vm_command(args.vm, args.before_manifest),
                'core': vm_command(args.before_vm, args.manifest),
                'both': vm_command(args.vm, args.manifest),
                'python': [args.python, ROOT / 'bench/mnist/python_mnist.py']}
    # A mismatched loop would attribute a workload change to the VM. Check the
    # actual inputs of both manifests, including the per-batch scalar reads.
    def workload(manifest):
        modules = {m['name']: m['path'] for m in json.loads(manifest.read_text())['modules']}
        return {name: sha256(Path(modules[name])) for name in
                ('torch.mnist_benchmark', 'torch.mnist.training', 'torch.mnist.network',
                 'torch.mnist.residual_block', 'torch.optim.adam', 'torch.nn.module')}

    hashes = workload(args.manifest)
    if hashes != workload(args.before_manifest):
        parser.error('MNIST model, training loop, optimizer or Module forwarding source differs')
    data = ROOT / 'build/datasets/mnist'
    inputs = dict(device=args.device, epochs=args.epochs, rounds=args.rounds,
                  first_round=args.first_round,
                  train_limit=args.train_limit, test_limit=args.test_limit,
                  workload=hashes, measurements='ATen' if args.observer else 'wall',
                  sha256={str(path): sha256(path) for path in
                          [args.before_vm, args.vm, args.before_manifest, args.manifest,
                           Path(args.python), ROOT / 'bench/mnist/python_mnist.py', *data.glob('*ubyte')]})
    (args.output / 'inputs.json').write_text(json.dumps(inputs, indent=2) + '\n')
    bench = ['--data', ROOT / 'build/datasets/mnist', '--device', args.device, '--epochs', args.epochs,
             '--seed', args.seed, '--batch-size', args.batch_size, '--train-limit', args.train_limit,
             '--test-limit', args.test_limit]
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTORCH_ENABLE_MPS_FALLBACK='0')
    for key in ('AMT_BOUNDARY_PROFILE', 'SPUTNIK_HEAP_STATS', 'DYLD_INSERT_LIBRARIES'):
        env.pop(key, None)
    if args.observer:
        env['DYLD_INSERT_LIBRARIES'] = str(args.observer.resolve())
    order = list(commands)
    random.Random(20261119).shuffle(order)
    rows = []
    for i in [-1, *range(args.first_round, args.first_round + args.rounds)]:
        offset = (max(0, i) // 2) % len(order)
        lanes = order[offset:] + order[:offset]
        if i % 2:
            lanes.reverse()
        samples = {}
        for lane in lanes:
            command = commands[lane] + bench + ['--checkpoint', (args.output / (lane + '.pt')).resolve()]
            command += ['--optimizer', 'packed'] if lane == 'python' else ['--execution-scope', 'run']
            log = args.output / f'{i}-{lane}.log'
            stdout, wall = command_result(command, env, 600, log)
            sample = parse_sample(stdout, wall)
            sample['lane'] = lane
            if sample['optimizer'] != ('packed' if lane == 'python' else 'matched'):
                raise ValueError(f'{lane} selected an unexpected optimizer')
            if args.observer:
                lines = log.read_text().splitlines()
                markers = [line.split() for line in lines if line.startswith('EPOCH_ATEN ')]
                ops = [line.split() for line in lines if line.startswith('OP_ATEN ')]
                assert len(markers) == args.epochs - 1 and len({row[2] for row in markers}) == 1
                sample['driver'] = []
                for _, epoch, _, wall_ns, cpu_ns in markers:
                    seen = {name: (int(count), int(cpu)) for _, ep, name, count, _, cpu in ops if ep == epoch}
                    assert seen['aten::item'][0] == item_reads
                    sample['driver'].append(dict(epoch=int(epoch), wall_ns=int(wall_ns), cpu_ns=int(cpu_ns),
                                                 outside_ns=int(cpu_ns) - sum(cpu for _, cpu in seen.values()),
                                                 counts={name: count for name, (count, _) in seen.items()}))
            samples[lane] = sample
        validate_samples(samples.values(), args)
        rows.append(dict(round=i, order=lanes, samples=samples))
        (args.output / 'results.json').write_text(json.dumps(rows, indent=1, allow_nan=False) + '\n')
        print(args.device, i, flush=True)


if __name__ == '__main__':
    main()
