"""Run ordered, numerically checked MNIST comparisons after prepare.py."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from prepare import LANG, TORCH, WORK

LANES = ['vm', 'native', 'python', 'vm-wrap', 'vm-unary', 'vm-opt', 'vm-both',
         'native-both', 'native-combo', 'vm-combo', 'python-foreach', 'python-readback',
         'vm-readback', 'native-readback']


def run(lane, device, mode, epochs, tag, round_index):
    impl, _, variant = lane.partition('-')
    case = 'both' if variant == 'combo' else (variant or 'base')
    if impl == 'python':
        script = (WORK / ('python-' + variant) if variant else TORCH) / 'bench/mnist/python_mnist.py'
        command = [os.environ.get('BENCH_PYTHON', sys.executable), script]
    elif impl == 'vm':
        command = [LANG / 'build/sputnik', 'run', WORK / (case + '.json'),
                   '--grant', 'ffi', '--grant', 'fs.read', '--']
    else:
        command = [WORK / ('bin-' + case) / 'torch.mnist_benchmark']
    command += ['--data', TORCH / 'build/datasets/mnist', '--epochs', str(epochs),
                '--device', device, '--batch-size', '32', '--train-limit', '2048',
                '--test-limit', '512', '--seed', '7', '--checkpoint', WORK / f'{tag}-{lane}.pt']
    command += ['--optimizer', 'packed'] if impl == 'python' else ['--execution-scope', 'run']
    if variant in ('opt', 'combo'):
        command.append('--scalar-moments')
    if mode == 'profile':
        command.append('--profile')

    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTORCH_ENABLE_MPS_FALLBACK='0',
               SPUTNIK_NATIVE_RUNTIME_ROOT=str(LANG))
    for key in ('AMT_BOUNDARY_PROFILE', 'SPUTNIK_HEAP_STATS', 'DYLD_INSERT_LIBRARIES'):
        env.pop(key, None)
    if mode == 'operators':
        env['DYLD_INSERT_LIBRARIES'] = str(WORK / 'operator_probe.dylib')
    if mode == 'boundary':
        env['AMT_BOUNDARY_PROFILE'] = '1'
    result = subprocess.run(command, cwd=TORCH, env=env, text=True, capture_output=True, timeout=600)
    log = WORK / f'{tag}-{round_index}-{lane}.log'
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f'{lane} failed. See {log}')
    lines = log.read_text().splitlines()
    sample = json.loads(next(line.removeprefix('MNIST_BENCH ') for line in lines if line.startswith('MNIST_BENCH ')))
    assert sample['device'] == device and sample['threads'] == 4 and sample['seed'] == 7
    assert (sample['train_count'], sample['test_count'], sample['parameters'], sample['batch_size']) == (2048, 512, 19706, 32)
    assert sample['optimizer'] == ('packed' if impl == 'python' else 'matched')
    if impl != 'python':
        assert sample['execution_scope'] == 'run'
    assert sample['profiled'] == (mode == 'profile') and len(sample['epochs']) == epochs
    assert abs(sample['checkpoint_loss'] - sample['epochs'][-1]['test_loss']) <= 1e-7
    assert sample['checkpoint_accuracy'] == sample['epochs'][-1]['accuracy']
    if mode == 'operators':
        markers = [line.split() for line in lines if line.startswith('EPOCH_ATEN ')]
        ops = [line.split() for line in lines if line.startswith('OP_ATEN ')]
        assert len(markers) == epochs - 1 and len({row[2] for row in markers}) == 1
        sample['operators'] = [
            dict(epoch=int(i), wall_ns=int(wall), cpu_ns=int(cpu),
                 ops={name: [int(count), int(w), int(c)] for _, ep, name, count, w, c in ops if ep == i})
            for _, i, _, wall, cpu in markers]
    if mode == 'boundary':
        events = [json.loads(line.removeprefix('AMT_BOUNDARY_PROFILE ')) for line in lines
                  if line.startswith('AMT_BOUNDARY_PROFILE ')]
        assert any(e['function'] == 'amt_execution_batch' for e in events)
        sample['boundary'] = {e['function']: e for e in events}
    return sample


def compare(ref, other):
    assert ref['interop_threads'] == other['interop_threads'] and ref['version'] == other['version']
    for a, b in zip(ref['epochs'], other['epochs']):
        assert a['accuracy'] == b['accuracy']
        assert max(abs(a[k] - b[k]) for k in ('train_loss', 'test_loss')) <= 1e-5


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('device', choices=['cpu', 'mps'])
    p.add_argument('mode', choices=['time', 'profile', 'operators', 'boundary'])
    p.add_argument('epochs', type=int)
    p.add_argument('rounds', type=int)
    p.add_argument('tag', help='new output basename')
    p.add_argument('lanes', nargs='+', choices=LANES)
    a = p.parse_args()
    if Path(a.tag).name != a.tag or min(a.rounds, a.epochs) < 1:
        p.error('supply a basename and positive epochs and rounds')
    if a.mode == 'operators' and a.epochs < 2:
        p.error('operator intervals need at least two epoch markers')
    if a.mode == 'boundary' and any(lane.startswith('python') for lane in a.lanes):
        p.error('C ABI boundary counters apply only to Sputnik')
    dest = WORK / (a.tag + '.json')
    if dest.exists():
        p.error(f'{dest} already exists. Choose a new tag')
    rows = []
    for i in range(-1 if a.mode in ('time', 'profile') else 0, a.rounds):
        order = list(a.lanes)
        random.Random(201119 + i // 2).shuffle(order)
        if i % 2:
            order.reverse()
        samples = {lane: run(lane, a.device, a.mode, a.epochs, a.tag, i) for lane in order}
        for sample in samples.values():
            compare(samples[order[0]], sample)
        rows.append(dict(round=i, order=order, samples=samples))
        dest.write_text(json.dumps(rows, indent=1, allow_nan=False) + '\n')
        print(a.tag, i, flush=True)
