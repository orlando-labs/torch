"""Attribute MNIST controlling-thread CPU time without adding device fences."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import ROOT, command_result, parse_sample, validate_samples
from compare_vm_layers import sha256

PHASES = ("train.setup", "train.batch", "train.transfer", "train.zero_grad",
          "train.forward_loss", "train.backward", "train.optimizer", "train.metrics",
          "eval.setup", "eval.batch", "eval.transfer", "eval.forward_loss", "eval.metrics")
COUNTERS = ("marks", "wall_ns", "cpu_ns", "aten_cpu_ns", "aten_calls", "items",
            "item_wall_ns", "item_cpu_ns")
NATIVE_MARK = '\nnative def host_mark(phase as Int) from "amt_mnist_host_mark"\n'


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"phase anchor must occur once: {old!r}")
    return source.replace(old, new, 1)


def marks(source, rules):
    for anchor, addition in rules:
        source = replace(source, anchor, addition)
    return source


def sputnik_sources(benchmark, training, fine):
    benchmark = marks(benchmark, [
        ('\nexport main\n', NATIVE_MARK + '\nexport main\n'),
        ('    train_loss = train_epoch', '    host_mark(0)\n    train_loss = train_epoch'),
        ('device:, profile:)\n    synchronize', 'device:, profile:)\n    host_mark(-1)\n    synchronize'),
        ('    (test_loss, accuracy) = evaluate', '    host_mark(8)\n    (test_loss, accuracy) = evaluate'),
        ('loss_fn, device:)\n    synchronize', 'loss_fn, device:)\n    host_mark(-1)\n    synchronize'),
        ('  print "MNIST_BENCH #{Json.generate(result)}"\n',
         '  print "MNIST_BENCH #{Json.generate(result)}"\n'
         '  host_mark(-2)\n  12000.times: host_mark(-3)\n  host_mark(-4)\n'),
    ])
    if fine:
        train, evaluate = training.split('\ndef evaluate')
        train = marks(train, [
            ('\nexport train_epoch, evaluate\n', NATIVE_MARK + '\nexport train_epoch, evaluate\n'),
            ('  batches.each', '  host_mark(1)\n  batches.each'),
            ('    features = features.to', '    host_mark(2)\n    features = features.to'),
            ('    optimizer.zero_grad!', '    host_mark(3)\n    optimizer.zero_grad!'),
            ('    loss = loss_fn', '    host_mark(4)\n    loss = loss_fn'),
            ('    loss.backward!', '    host_mark(5)\n    loss.backward!'),
            ('    optimizer.step!', '    host_mark(6)\n    optimizer.step!'),
            ('    total_loss +=', '    host_mark(7)\n    total_loss +='),
            ('  total_loss / seen', '    host_mark(1)\n  total_loss / seen'),
        ])
        evaluate = marks(evaluate, [
            ('    batches.each', '    host_mark(9)\n    batches.each'),
            ('      features = features.to', '      host_mark(10)\n      features = features.to'),
            ('      logits = model(features)\n      total_loss += loss_fn(logits, labels).item',
             '      host_mark(11)\n      logits = model(features)\n'
             '      loss = loss_fn(logits, labels)\n      host_mark(12)\n      total_loss += loss.item'),
            ('      correct +=', '      loss = null\n      correct +='),
            ('    metrics =', '      host_mark(9)\n    metrics ='),
        ])
        training = train + '\ndef evaluate' + evaluate
    return benchmark, training


def python_source(source, fine):
    source = marks(source, [
        ('\nclass BatchProfile:', '\nfrom ctypes import CDLL, c_int\n'
         'from os import environ\n\n'
         'host_mark = CDLL(environ["DYLD_INSERT_LIBRARIES"]).mnist_host_mark\n'
         'host_mark.argtypes = [c_int]\nhost_mark.restype = None\n\n\nclass BatchProfile:'),
        ('        train_loss = train_epoch', '        host_mark(0)\n        train_loss = train_epoch'),
        ('args.device, profile)\n        synchronize', 'args.device, profile)\n        host_mark(-1)\n        synchronize'),
        ('        test_loss, accuracy = evaluate', '        host_mark(8)\n        test_loss, accuracy = evaluate'),
        ('loss_fn, args.device)\n        synchronize', 'loss_fn, args.device)\n        host_mark(-1)\n        synchronize'),
        ('    print("MNIST_BENCH " + json.dumps(result, allow_nan=False), flush=True)\n',
         '    print("MNIST_BENCH " + json.dumps(result, allow_nan=False), flush=True)\n'
         '    host_mark(-2)\n    for _ in range(12000):\n        host_mark(-3)\n    host_mark(-4)\n'),
    ])
    if fine:
        before, body = source.split('\ndef train_epoch')
        train, body = body.split('\n@torch.no_grad()')
        evaluate, after = body.split('\ndef main')
        train = marks(train, [
            ('    for features, labels', '    host_mark(1)\n    for features, labels'),
            ('        features, labels = features.to', '        host_mark(2)\n        features, labels = features.to'),
            ('        optimizer.zero_grad()', '        host_mark(3)\n        optimizer.zero_grad()'),
            ('        loss = loss_fn', '        host_mark(4)\n        loss = loss_fn'),
            ('        loss.backward()', '        host_mark(5)\n        loss.backward()'),
            ('        optimizer.step()', '        host_mark(6)\n        optimizer.step()'),
            ('        total_loss +=', '        host_mark(7)\n        total_loss +='),
            ('    return total_loss', '        host_mark(1)\n    return total_loss'),
        ])
        evaluate = marks(evaluate, [
            ('    for features, labels', '    host_mark(9)\n    for features, labels'),
            ('        features, labels = features.to', '        host_mark(10)\n        features, labels = features.to'),
            ('        logits = model(features)\n        total_loss += loss_fn(logits, labels).item()',
             '        host_mark(11)\n        logits = model(features)\n'
             '        loss = loss_fn(logits, labels)\n        host_mark(12)\n        total_loss += loss.item()'),
            ('        correct +=', '        del loss\n        correct +='),
            ('    return total_loss', '        host_mark(9)\n    return total_loss'),
        ])
        source = before + '\ndef train_epoch' + train + '\n@torch.no_grad()' + evaluate + '\ndef main' + after
    return source


def guard_source(name, source):
    if name == 'torch.nn.module':
        start = source.index('  def stateful?():\n')
        end = source.index('\n\n', start)
        body = source[start:end]
        marked = replace(body, '    if @modules.empty?:',
                         '    host_mark(20)\n    result = if @modules.empty?:')
        return replace(source, body, marked + '\n    host_mark(22)\n    result')
    return replace(source, '  def stateful?(): training? and @tracking',
                   '  def stateful?():\n    host_mark(21)\n    result = training? and @tracking\n'
                   '    host_mark(22)\n    result')


def prepare(args):
    observer = args.work / 'host_phase_probe.dylib'
    spec = json.loads(args.manifest.read_text())
    extension = spec['native_extensions'][0]
    lib, = extension['library_dirs']
    observer_source = HERE / 'host_phase_probe.cpp'
    stamp = args.work / 'host-phase-build.json'
    includes = extension['include_dirs'][:2]
    signature = json.dumps(dict(source=sha256(observer_source), includes=includes, lib=lib))
    if not observer.exists() or not stamp.exists() or stamp.read_text() != signature:
        temporary = observer.with_suffix('.tmp.dylib')
        subprocess.run(['clang++', '-std=c++20', '-O2', '-dynamiclib',
                        *('-I' + path for path in includes),
                        observer_source, '-L' + lib, '-ltorch_cpu', '-lc10',
                        '-Wl,-rpath,' + lib, '-o', temporary], check=True)
        temporary.replace(observer)
        stamp.write_text(signature)
    py = ROOT / 'bench/mnist/python_mnist.py'
    modes = ['fine', 'coarse'] + (['guard'] if 'guard' in args.modes else [])
    for mode in modes:
        spec = json.loads(args.manifest.read_text())
        modules = {m['name']: m for m in spec['modules']}
        benchmark = modules['torch.mnist_benchmark']
        training = modules['torch.mnist.training']
        a, b = sputnik_sources(Path(benchmark['path']).read_text(),
                                Path(training['path']).read_text(), mode != 'coarse')
        sources = [(benchmark, a), (training, b)]
        if mode == 'guard':
            a = replace(a, '  host_mark(-2)', '  host_mark(-5)\n  12000.times:\n    host_mark(20)\n'
                        '    host_mark(22)\n  host_mark(-2)')
            sources[0] = (benchmark, a)
            for name in ('torch.nn.module', 'torch.nn.batch_norm'):
                module = modules[name]
                source = guard_source(name, Path(module['path']).read_text())
                sources.append((module, source + NATIVE_MARK))
        if mode == 'guard':
            updated = {module['name']: source for module, source in sources}
            sources = [(module, updated.get(module['name'], Path(module['path']).read_text()))
                       for module in spec['modules']]
        for module, source in sources:
            if mode == 'guard':
                # Imports discover adjacent modules. Keep all providers inside
                # the isolated graph when a package implementation is replaced.
                source_path = args.work / 'guard-sources' / Path(module['path']).relative_to(ROOT)
                source_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                source_path = args.work / (mode + '-' + module['name'] + '.s')
            source_path.write_text(source)
            module['path'] = str(source_path)
        spec['native_extensions'][0]['sources'].append(str(HERE / 'host_phase_bridge.cpp'))
        (args.work / (mode + '.json')).write_text(json.dumps(spec, indent=1) + '\n')
        (args.work / (mode + '.py')).write_text(python_source(py.read_text(), mode != 'coarse'))


def read_probe(log, args, mode):
    phases = [{} for _ in range(args.epochs)]
    calibration = []
    for line in log.read_text().splitlines():
        if line.startswith('HOST_PHASE '):
            epoch, phase, *values = map(int, line.split()[1:])
            assert 1 <= epoch <= args.epochs and 0 <= phase < len(PHASES)
            assert len(values) == len(COUNTERS)
            assert PHASES[phase] not in phases[epoch - 1]
            phases[epoch - 1][PHASES[phase]] = dict(zip(COUNTERS, values))
        if line.startswith('HOST_CAL '):
            calibration.append(list(map(int, line.split()[1:])))
    (_, ticks, cpu), = calibration
    assert ticks == 12000 and cpu > 0
    train = (args.train_limit + args.batch_size - 1) // args.batch_size
    test = (args.test_limit + args.batch_size - 1) // args.batch_size
    for epoch in phases:
        assert tuple(epoch) == PHASES
        assert sum(epoch[k]['items'] for k in PHASES[:8]) == train
        assert sum(epoch[k]['items'] for k in PHASES[8:]) == 2 * test
        if mode != 'coarse':
            assert epoch['train.metrics']['items'] == train
            assert epoch['eval.metrics']['items'] == 2 * test
        expected_marks = ([1, train + 1, *([train] * 6), 1, test + 1, *([test] * 3)]
                          if mode != 'coarse' else [int(k.endswith('.setup')) for k in PHASES])
        assert [v['marks'] for v in epoch.values()] == expected_marks
        assert all(v['cpu_ns'] >= v['aten_cpu_ns'] >= v['item_cpu_ns'] >= 0 for v in epoch.values())
    return dict(phases=phases, calibration_ns_per_call=cpu / ticks)


def read_guard(log, epochs):
    rows = []
    calibration = []
    for line in log.read_text().splitlines():
        if line.startswith('STATEFUL '):
            epoch, phase, roots, modules, batch_norm, cpu_ns = map(int, line.split()[1:])
            assert PHASES[phase] in ('train.forward_loss', 'eval.forward_loss')
            assert modules + batch_norm >= roots > 0 and cpu_ns > 0
            rows.append(dict(epoch=epoch, phase=PHASES[phase], roots=roots, modules=modules,
                             batch_norm=batch_norm, cpu_ns=cpu_ns))
        if line.startswith('STATEFUL_CAL '):
            calibration.append(list(map(int, line.split()[1:])))
    (ticks, cpu_ns), = calibration
    assert ticks == 12000 and cpu_ns > 0
    assert [(row['epoch'], row['phase']) for row in rows] == [
        (i, phase) for i in range(1, epochs + 1) for phase in ('train.forward_loss', 'eval.forward_loss')]
    return dict(stateful=rows, stateful_calibration_ns_per_pair=cpu_ns / ticks)


def measure(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    lanes = ['vm', 'python']
    if args.before_vm:
        lanes.insert(0, 'vm-before')
    bench = ['--data', ROOT / 'build/datasets/mnist', '--device', args.device, '--epochs', args.epochs,
             '--seed', args.seed, '--batch-size', args.batch_size, '--train-limit', args.train_limit,
             '--test-limit', args.test_limit]
    observer = args.work / 'host_phase_probe.dylib'
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTORCH_ENABLE_MPS_FALLBACK='0',
               SPUTNIK_NATIVE_RUNTIME_ROOT=str(args.vm.resolve().parents[1]))
    for key in ('AMT_BOUNDARY_PROFILE', 'SPUTNIK_HEAP_STATS', 'DYLD_INSERT_LIBRARIES'):
        env.pop(key, None)
    sources = [args.vm, args.manifest, Path(args.python), observer,
               ROOT / 'bench/mnist/python_mnist.py', *args.work.glob('*.s'), *args.work.glob('*.py')]
    if args.before_vm:
        sources.append(args.before_vm)
    out.joinpath('inputs.json').write_text(json.dumps(dict(
        device=args.device, epochs=args.epochs, rounds=args.rounds, modes=args.modes,
        train_limit=args.train_limit, test_limit=args.test_limit, batch_size=args.batch_size, seed=args.seed,
        hashes={str(path): sha256(path) for path in sources}), indent=1) + '\n')
    rows = []
    for i in range(-1, args.rounds):
        offset = (max(i, 0) // 2) % len(lanes)
        order = lanes[offset:] + lanes[:offset]
        if i % 2:
            order.reverse()
        modes = args.modes if i % 2 == 0 else args.modes[::-1]
        for mode in modes:
            samples = {}
            run_env = env if mode == 'stock' else dict(env, DYLD_INSERT_LIBRARIES=str(observer))
            for lane in order:
                if lane != 'python':
                    spec = args.manifest if mode == 'stock' else args.work / (mode + '.json')
                    vm = args.before_vm if lane == 'vm-before' else args.vm
                    cmd = [vm, 'run', spec, '--grant', 'ffi', '--grant', 'fs.read', '--']
                    extra = ['--execution-scope', 'run']
                else:
                    source = ROOT / 'bench/mnist/python_mnist.py' if mode == 'stock' else args.work / (mode + '.py')
                    cmd = [args.python, source]
                    extra = ['--optimizer', 'packed']
                log = out / f'{i}-{mode}-{lane}.log'
                stdout, wall = command_result(cmd + bench + extra + ['--checkpoint', out / (lane + '.pt')],
                                              run_env, 600, log)
                sample = parse_sample(stdout, wall)
                sample['lane'] = lane
                assert sample['optimizer'] == ('packed' if lane == 'python' else 'matched')
                if mode != 'stock':
                    sample.update(read_probe(log, args, mode))
                if mode == 'guard' and lane != 'python':
                    sample.update(read_guard(log, args.epochs))
                samples[lane] = sample
            validate_samples(samples.values(), args)
            rows.append(dict(round=i, mode=mode, order=order, samples=samples))
            (out / 'results.json').write_text(json.dumps(rows, indent=1, allow_nan=False) + '\n')
            print(args.device, i, mode, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--vm', type=Path, default=ROOT.parent / 'sputnik-lang/build/sputnik')
    parser.add_argument('--before-vm', type=Path, help='include a saved VM using the same manifest')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'build/torch.mnist_benchmark.build.json')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--output', type=Path, help='omit to prepare diagnostic sources only')
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--train-limit', type=int, default=2048)
    parser.add_argument('--test-limit', type=int, default=512)
    parser.add_argument('--modes', nargs='+', choices=['stock', 'coarse', 'fine', 'guard'],
                        default=['fine', 'coarse'])
    args = parser.parse_args()
    if min(args.epochs, args.rounds) < 1:
        parser.error('epochs and rounds must be positive')
    if not (1 <= args.train_limit <= 60000 and 1 <= args.test_limit <= 10000):
        parser.error('split size exceeds MNIST bounds')
    if len(set(args.modes)) != len(args.modes):
        parser.error('probe modes must be distinct')
    args.work = args.work.resolve()
    args.output = args.output.resolve() if args.output else None
    args.seed, args.batch_size, args.threads = 7, 32, 4
    args.profile, args.execution_scope = False, 'run'
    args.accuracy_atol, args.loss_atol = 0, 1e-5
    args.work.mkdir(parents=True, exist_ok=True)
    prepare(args)
    if args.output:
        measure(args)


if __name__ == '__main__':
    main()
