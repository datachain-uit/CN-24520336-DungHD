"""Reproduce the locked test sample without viewing images or model outputs."""
from pathlib import Path
import csv, hashlib, io, json
import numpy as np

root = Path(__file__).resolve().parent
seed = 20270102
src = root.parents[1] / 'baselines/FULL_TRAIN/ddr_19/runs/A0_s42/test.npz'
with np.load(src, allow_pickle=False) as z:
    ids = list(map(str, z['ids']))
    if len(ids)!=3759 or len(set(ids))!=3759 or not np.isin(z['y'], range(5)).all():
        raise ValueError('Unexpected test set')
with (root.parent/'review_69.csv').open(encoding='utf-8-sig',newline='') as f:
    rows = list(csv.DictReader(f))
excluded = [r['id_i'] for r in rows if r['id_i'].startswith('test/') and r['id_j'].startswith('train/')]
frame = sorted(set(ids)-set(excluded))
if len(rows)!=69 or len(excluded)!=11 or len(frame)!=3748:
    raise ValueError('Check prior review')
idx = np.random.Generator(np.random.PCG64(seed)).choice(len(frame),200,replace=False)
buf = io.StringIO()
w = csv.writer(buf,lineterminator='\n')
w.writerow(['draw','test_id'])
for i,j in enumerate(idx,1):
    w.writerow([i,frame[j]])
digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
lock = dict(seed=seed, algorithm='NumPy PCG64 choice without replacement, sorted test IDs',
            source_commit='4c2d9f44d95634f6a3ee19091912bc572374e749',test=3759, excluded=11,
            eligible=len(frame),sample=200,frame_sha256=digest('\n'.join(frame)),
            sample_sha256=digest(buf.getvalue()))
files={'sample_manifest.csv':buf.getvalue(),'sample_lock.json':json.dumps(lock,indent=2)+'\n'}
for name,data in files.items():
    p=root/name
    if p.exists() and p.read_text(encoding='utf8')!=data:
        raise ValueError('Mismatch: '+name+'; existing file preserved')
for name,data in files.items():
    if not (root/name).exists():
        (root/name).write_bytes(data.encode())
print('PASS: 3759 - 11 = 3748; 200 unique test IDs; seed',seed)
