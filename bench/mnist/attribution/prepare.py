"""Prepare isolated copies of the MNIST graph and selected full-native probes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
TORCH = HERE.parents[2]
LANG = Path(os.environ.get('SPUTNIK_ROOT', TORCH.parent / 'sputnik-lang')).resolve()
WORK = Path(os.environ.get('MNIST_ATTRIBUTION_WORK', TORCH / 'build/mnist-attribution')).resolve()
MANIFEST = TORCH / 'build/torch.mnist_benchmark.build.json'
CASES = {'base': [], 'wrap': ['wrap'], 'unary': ['unary'], 'opt': ['opt'],
         'both': ['wrap', 'unary', 'opt'], 'readback': ['readback']}


def apply_patch(case_dir, name):
    if name == 'wrap':
        # The diagnostic bypasses the whole constructor in a private copy.
        # Accept both the original one-line and the checked multi-line body.
        source = case_dir / 'src/tensor/tensor.s'
        text = source.read_text()
        start = text.index('  def init(data):', text.index('\nclass Tensor:\n'))
        end = text.index('\n\n', start)
        source.write_text(text[:start] + '  def init(data): @core = data' + text[end:])
        return
    subprocess.run(['patch', '-s', '-p1', '-i', str(HERE / (name + '.patch'))],
                   cwd=case_dir, check=True)


def prepare(tag):
    spec = json.loads(MANIFEST.read_text())
    root = WORK / tag
    if CASES[tag]:
        for module in spec['modules']:
            source = Path(module['path'])
            target = root / source.relative_to(TORCH)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            module['path'] = str(target)
        for patch in CASES[tag]:
            apply_patch(root, patch)
    (WORK / (tag + '.json')).write_text(json.dumps(spec, indent=2) + '\n')


def build(tag):
    folder = WORK / ('bin-' + tag)
    folder.mkdir(exist_ok=True)
    proc = subprocess.run([LANG / 'build/sputnik', 'build', WORK / (tag + '.json'),
                           '--target', 'native', '--out-dir', folder, '--grant', 'ffi',
                           '--grant', 'fs.read', '--require-full-native'],
                          cwd=TORCH, text=True, stdout=subprocess.PIPE, check=True)
    (WORK / (tag + '-build.log')).write_text(proc.stdout)
    info = json.loads(proc.stdout)
    assert info['native_graph_full_coverage'] and info['native_graph_vm_independent']
    assert info['status'] == 'ok' and not info['native_bytecode_fallback']
    assert info['native_graph_vm_fallback_code_count'] == 0
    assert info['native_graph_code_count'] == info['native_graph_native_code_count']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', nargs='*', choices=CASES, default=[])
    parser.add_argument('--observer', action='store_true', help='build the macOS ATen diagnostic library')
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    for tag in CASES:
        prepare(tag)
    for variant in ('foreach', 'readback'):
        python_dir = WORK / ('python-' + variant)
        ref = python_dir / 'bench/mnist/python_mnist.py'
        ref.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TORCH / 'bench/mnist/python_mnist.py', ref)
        apply_patch(python_dir, 'python-' + variant)
    for tag in args.native:
        build(tag)
    if args.observer:
        prefix = Path(json.loads((TORCH / 'build/native-lock.json').read_text())['torch_prefix'])
        subprocess.run(['clang++', '-std=c++20', '-O2', '-dynamiclib', '-I' + str(prefix / 'include'),
                        HERE / 'operator_probe.cpp', '-L' + str(prefix / 'lib'), '-ltorch_cpu',
                        '-lc10', '-Wl,-rpath,' + str(prefix / 'lib'), '-o', WORK / 'operator_probe.dylib'],
                       check=True)
