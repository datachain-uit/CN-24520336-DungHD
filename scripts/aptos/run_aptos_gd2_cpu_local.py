#!/usr/bin/env python3
"""Execute APTOS GD2's existing CPU_TEST from an .ipynb on Windows/Linux.

No GPU, notebook mutation, kernel or Jupyter required. The script reconstructs the
same gd2.py / training_code.sha256 / mvp_oracle.py as cell 21 of the notebook.
On native Windows it adds a Windows-only fcntl adapter for the CPU coordinator lock.
It never replaces any training code or alters the source notebook.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SECTIONS = [
    '01_runtime','02_audit','03_data','04_model','05_loss','06_grid',
    '07_tests','08_engine','09_metrics','10_ckpt','11_scheduler','12_tune',
    '13_lock','14_eval','15_oof','16_stats','17_main',
]
TRAIN_SECTIONS = [x for x in SECTIONS if x not in ('07_tests','15_oof','16_stats','17_main')]

WINDOWS_FCNTL = '''\
"""Windows-only compatibility adapter for the exclusive CPU_TEST output lock."""
import msvcrt
LOCK_EX = 2
LOCK_NB = 4

def flock(stream, operation):
    if operation != (LOCK_EX | LOCK_NB):
        raise NotImplementedError("Only non-blocking exclusive lock is supported")
    stream.seek(0, 2)
    if stream.tell() == 0:
        stream.write("0")
        stream.flush()
    stream.seek(0)
    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
'''


def cell_text(cell):
    src = cell.get('source', [])
    return ''.join(src) if isinstance(src, list) else src


def extract(notebook):
    cells = notebook.get('cells', [])
    if len(cells) != 22:
        raise ValueError('Expected 22-cell GD2 notebook; verify the selected file')
    config_source = cell_text(cells[1])
    namespace = {}
    exec(compile(config_source, '<notebook CONFIG>', 'exec'), namespace)
    config = namespace['CONFIG']
    sections, oracle = {}, None
    for ix, cell in enumerate(cells):
        if cell.get('cell_type') != 'code':
            continue
        src = cell_text(cell)
        if src.startswith('%%gd2 '):
            header, sep, body = src.partition('\n')
            name = header.split(' ', 1)[1].strip()
            if not sep or name in sections:
                raise ValueError(f'Invalid/duplicate %%gd2 section in cell {ix}: {name}')
            compile(body, f'{name}.py', 'exec')
            sections[name] = body
        elif src.startswith('%%gd2_oracle'):
            _, sep, oracle = src.partition('\n')
            if not sep:
                raise ValueError('Empty oracle cell')
            compile(oracle, 'mvp_oracle.py', 'exec')
    if sorted(sections) != SECTIONS or oracle is None:
        raise ValueError(f'Notebook sections differ: {sorted(sections)}')
    if 'training_code.sha256' not in cell_text(cells[21]):
        raise ValueError('N42 update missing. Use notebook with N41/N42/QD35 fixes.')
    if config['BOUNDARY_AXES'] != {'SORD': 's', 'MEAN_VARIANCE': 'lambda1'}:
        raise ValueError('QĐ35 axes not set correctly in notebook CONFIG')
    train_source = '\n'.join(sections[k] for k in TRAIN_SECTIONS)
    training_sha = hashlib.sha256(train_source.encode('utf-8')).hexdigest()
    runner = '\n'.join(sections[k].rstrip() + '\n' for k in SECTIONS)
    compile(runner, 'gd2.py', 'exec')
    return config, runner, oracle, training_sha


def main():
    p = argparse.ArgumentParser(description='APTOS GD2 CPU_TEST, native Windows/Linux')
    p.add_argument('--notebook', default='notebooks/aptos/baselines/FullTrainAptosGD2/aptos_gd2_9baselines.ipynb')
    p.add_argument('--data-root', default=None, help='Directory with train.csv and train_images/*.png')
    p.add_argument('--s0-root', default='data/aptos', help='Directory with splits/, reproducibility/, data_quality/')
    p.add_argument('--output-root', default=str(Path(tempfile.gettempdir()) / 'aptos_gd2_cpu_local'))
    a = p.parse_args()
    nb_path = Path(a.notebook).resolve()
    if not nb_path.is_file():
        p.error(f'Notebook not found: {nb_path}')
    config, runner, oracle, training_sha = extract(json.loads(nb_path.read_text(encoding='utf-8-sig')))
    config['MODE'] = 'CPU_TEST'
    config['GPU_MODE'] = 'SINGLE'
    config['NUM_WORKERS'] = 0  # CPU-only; avoid Linux fork multiprocessing on native Windows.
    config['OUTPUT_ROOT'] = str(Path(a.output_root).resolve())
    config['CACHE_ROOT'] = str((Path(a.output_root).resolve() / 'local_rgb_cache'))
    config['S0_ROOT'] = str(Path(a.s0_root).resolve())
    config['DATA_ROOT'] = str(Path(a.data_root).resolve()) if a.data_root else str(Path('__aptos_data_not_attached__').resolve())
    out = Path(config['OUTPUT_ROOT'])
    if not out.exists():
        out.mkdir(parents=True)
    print('Notebook: ', nb_path, flush=True)
    print('S0_ROOT:  ', config['S0_ROOT'], flush=True)
    print('DATA_ROOT:', config['DATA_ROOT'], flush=True)
    print('OUTPUT:   ', out, flush=True)
    print('TRAINING SHA256:', training_sha, flush=True)
    if not (Path(config['DATA_ROOT']) / 'train.csv').is_file():
        print('WARNING: train.csv missing; real-data checks will SKIP.', flush=True)
    if not (Path(config['S0_ROOT']) / 'splits' / 'splits.json').is_file():
        print('WARNING: S0 splits.json missing; real-data partition check will SKIP.', flush=True)
    with tempfile.TemporaryDirectory(prefix='gd2_cpu_local_') as tmp:
        temp = Path(tmp)
        (temp / 'gd2.py').write_text(runner, encoding='utf-8')
        (temp / 'mvp_oracle.py').write_text(oracle, encoding='utf-8')
        (temp / 'training_code.sha256').write_text(training_sha, encoding='ascii')
        (temp / 'config.json').write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')
        if os.name == 'nt':
            (temp / 'fcntl.py').write_text(WINDOWS_FCNTL, encoding='utf-8')
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['PYTHONUNBUFFERED'] = '1'
        log_path = out.with_name(out.name + '_cpu_tests_local.log')
        command = [sys.executable, str(temp / 'gd2.py'), '--config', str(temp / 'config.json')]
        with log_path.open('w', encoding='utf-8') as log, subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace'
        ) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
            return_code = process.wait()
    result_path = out / 'cpu_tests.json'
    print('\nLog:', log_path, flush=True)
    if return_code != 0:
        print(f'CPU_TEST failed with return code {return_code}. Review log.', flush=True)
        return return_code
    if not result_path.is_file():
        print('ERROR: CPU_TEST did not produce cpu_tests.json', flush=True)
        return 2
    results = json.loads(result_path.read_text(encoding='utf-8'))
    print('CPU_TEST:', json.dumps({k: results.get(k) for k in ['total','passed','failed','skipped']}, ensure_ascii=False), flush=True)
    print('Result:', result_path, flush=True)
    if results.get('failed', 1) or results.get('skipped', 1):
        print('NOT N39 COMPLETE: need failed=0 AND skipped=0. Attach authentic APTOS/S0 data for real-data tests.', flush=True)
        return 2
    print('PASS: 0 FAIL, 0 SKIP. Save JSON and log as evidence for N39.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        raise SystemExit(2)
