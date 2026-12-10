# Isolated compatibility oracle. Pinned read-only excerpts of aptos_mvp.ipynb
# SHA256 437e7abdc411ddef9b965b4681134063443ab48551929f97b898e0da13c833eb
import math, hashlib, random, os, shutil, logging, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from scipy.optimize import minimize_scalar
K=5
LOG=logging.getLogger("mvp-oracle")
MODE="FULL_TRAIN"
GIT_COMMIT=PROTOCOL_REF="compatibility test"
CACHE={}
def memory_report():return ""
def require(condition, message):
    if not condition: raise RuntimeError(message)

def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)): return [clean(v) for v in obj]
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    if isinstance(obj, (float, np.floating)): return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, Path): return str(obj)
    return obj

def digest(obj):
    return hashlib.sha256(json.dumps(clean(obj), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''): h.update(chunk)
    return h.hexdigest()

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def load_s0():
    root = Path(S0_ROOT)
    required = ['splits/splits.json', 'splits/clusters.csv', 'splits/acquisition_groups.csv',
        'splits/sensitivity_test_masks_preregistered.csv', 'data_quality/image_manifest.csv',
        'data_quality/excluded_images.csv', 'reproducibility/s0_version_manifest.json',
        'reproducibility/file_hashes.json', 'reproducibility/sensitivity_preregistration.json']
    for name in required:
        require((root / name).is_file(), 'Thiếu S0-v1.0: ' + str(root / name))
    hashes = read_json(root / 'reproducibility/file_hashes.json')['sha256']
    for name in required:
        if name != 'reproducibility/file_hashes.json':
            require(name in hashes and sha_file(root / name) == hashes[name], 'S0 metadata checksum sai: ' + name)
    split = read_json(root / 'splits/splits.json')
    
    manifest = read_json(root / 'reproducibility/s0_version_manifest.json')

    if MODE == 'FULL_TRAIN':
        require(
            manifest.get('status') == 'approved_frozen'
            and manifest.get('official') is True
            and bool(manifest.get('advisor_approval_ref')),
            'S0 chưa được phê duyệt theo QĐ24'
        )

    split_hash = sha_file(root / 'splits/splits.json')
    require(split_hash == manifest['splits_json_sha256'], 'S0 split khác manifest')
    require(split_hash.startswith('d53328d2') and split_hash.endswith('394e27ca'), 'Không phải split S0-v1.0 được duyệt QĐ24')
    require(split['version'] == manifest['version'], 'S0 version mâu thuẫn')
    scenario = split['main_scenario']; folds = sorted(split['scenarios'][scenario], key=lambda f: f['fold'])
    require([f['fold'] for f in folds] == list(range(5)), 'S0 cần đúng 5 fold, chỉ số 0..4')
    def table(name):
        frame = pd.read_csv(root / name, dtype={'id_code': str}).set_index('id_code')
        require(not frame.index.duplicated().any(), 'S0 lặp ID: ' + name)
        return frame
    im = table('data_quality/image_manifest.csv'); cl = table('splits/clusters.csv')
    ac = table('splits/acquisition_groups.csv'); ex = pd.read_csv(root / 'data_quality/excluded_images.csv', dtype={'id_code': str}).set_index('id_code')
    require(set(im.index) == set(cl.index) == set(ac.index), 'Inventory S0 mâu thuẫn')
    csv = Path(DATA_ROOT) / 'train.csv'
    require(csv.is_file(), 'Thiếu file: ' + str(csv))
    source = pd.read_csv(csv, dtype={'id_code': str}).set_index('id_code')
    require('diagnosis' in source and not source.index.duplicated().any(), 'train.csv cần id_code, diagnosis duy nhất')
    require(set(source.index) == set(im.index), 'train.csv khác inventory S0')
    for labels in (source.diagnosis, cl.grade, ac.grade):
        require(np.array_equal(labels.loc[im.index], im.grade), 'Nhãn nguồn khác S0')
    require(im.grade.isin(range(K)).all(), 'Nhãn ngoài 0..4')
    eligible = set(im.index) - set(ex.index)
    require(set(cl.index[cl.excluded]) == set(ex.index), 'Exclusion S0 mâu thuẫn')
    require(len(eligible) == manifest['eligible_images'], 'Số ảnh eligible sai')
    observed_counts = im.loc[sorted(eligible)].grade.value_counts().sort_index()
    require({str(k): int(v) for k, v in observed_counts.items()} == manifest['eligible_grade_counts'], 'S0 grade counts sai')
    masks = pd.read_csv(root / 'splits/sensitivity_test_masks_preregistered.csv', dtype={'id_code': str})
    prereg = read_json(root / 'reproducibility/sensitivity_preregistration.json')
    require(prereg['no_resplitting'] and digest(masks.to_dict('records')) == prereg['masks_sha256'], 'Sensitivity masks sai')
    require(sha_file(root / 'reproducibility/sensitivity_preregistration.json') == manifest['sensitivity_preregistration_sha256'], 'Sensitivity manifest sai')
    seen = set(); partitions = []
    for fold in folds:
        parts = {p: set(fold[p]) for p in ('train', 'validation', 'test')}
        require(set.union(*parts.values()) == eligible, 'Fold không phủ đúng S0 eligible')
        for p, ids in parts.items():
            require(ids and len(ids) == len(fold[p]), 'Partition rỗng hoặc lặp ID')
            for q, other in parts.items():
                if p >= q: continue
                require(not ids & other, 'Rò rỉ ID giữa ' + p + '/' + q)
                for frame, columns in ((cl, ['exact_cluster_id', 'identity_cluster_id', 's0_cluster_id']), (im, ['pixel_sha256'])):
                    for col in columns:
                        a = frame.loc[sorted(ids), col]; b = frame.loc[sorted(other), col]
                        require(a.notna().all() and b.notna().all() and not set(a) & set(b), 'Rò rỉ/thiếu cluster: ' + col)
            partitions.append({'fold': fold['fold'], 'partition': p, 'n': len(ids)})
        require(not seen & parts['test'], 'Test folds lặp ID'); seen.update(parts['test'])
        fm = masks[masks.fold == fold['fold']]
        require(len(fm) == len(parts['test']) and set(fm.id_code) == parts['test'], 'Mask không khớp Test')
        expected = set(im.loc[sorted(parts['test'])].reset_index().drop_duplicates('pixel_sha256').id_code)
        require(set(fm.loc[fm.unique_pixel_test_keep, 'id_code']) == expected, 'Unique-pixel mask sai')
        require((fm.phash4_filtered_test_keep == ~fm.unverified_phash_le4_to_train).all(), 'pHash mask sai')
    require(seen == eligible, 'OOF Test phải phủ S0 đúng một lần')
    return {'root': root, 'folds': folds, 'images': im, 'clusters': cl, 'acquisition': ac,
        'masks': masks, 'eligible': eligible, 'scenario': scenario,
        'summary': {'version': manifest['version'], 'split_sha256': split_hash,
        'dataset_fingerprint': manifest['dataset_fingerprint'], 'eligible_count': len(eligible),
        'manifest_status': manifest['status'],
        'advisor_approval_ref': manifest.get('advisor_approval_ref'),
        'git_commit': GIT_COMMIT,
        'protocol_ref': PROTOCOL_REF,
        'partitions': partitions}}

def cache_directory(s0):
    namespace = digest({
        'dataset_fingerprint': s0['summary']['dataset_fingerprint'],
        'split_sha256': s0['summary']['split_sha256'],
        'data_root': str(Path(DATA_ROOT).resolve()),
        'input_size': CFG['input_size'],
        'crop_threshold': CFG['crop_threshold'],
        'preprocess': 'RGB_crop_threshold_pad_square_resize_bilinear_uint8_v1',
    })[:20]
    return Path(DISK_CACHE_ROOT) / namespace

def preload(ids, s0):
    folder = cache_directory(s0)
    ordered = list(dict.fromkeys(ids))
    pending = []
    # CACHE chỉ giữ đường dẫn, tuyệt đối không giữ ndarray/memmap.
    for iid in ordered:
        if iid in CACHE:
            continue
        require(iid.replace('_', '').replace('-', '').isalnum(), 'ID không hợp lệ: ' + str(iid))
        path = folder / iid[:2] / (iid + '.npy')
        if path.is_file():
            # Kiểm header trước khi dùng cache từ phiên trước.
            try:
                mm = np.load(path, mmap_mode='r', allow_pickle=False)
                valid = mm.shape == (CFG['input_size'], CFG['input_size'], 3) and mm.dtype == np.uint8
                del mm
            except (OSError, ValueError, EOFError):
                valid = False
            if valid:
                CACHE[iid] = str(path)
                continue
            path.unlink(missing_ok=True)
        pending.append((iid, path))
    if not pending:
        return

    estimated = len(pending) * (CFG['input_size']**2 * 3 + 512)
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    require(free > estimated + 512*1024**2,
            f'Không đủ ổ đĩa /kaggle/working cho disk cache: cần thêm ~{estimated/1024**3:.2f} GiB và 0.5 GiB dự phòng')
    LOG.info('Disk cache: tạo %d ảnh uint8 vào %s (không cache RAM). %s',
             len(pending), folder, memory_report())

    def read_image(item):
        iid, path = item
        source = Path(DATA_ROOT) / 'train_images' / (iid + '.png')
        require(source.is_file(), 'Thiếu ảnh: ' + str(source))
        with Image.open(source) as image:
            a = np.asarray(image.convert('RGB'))
        ys, xs = np.where(a.max(2) > CFG['crop_threshold'])
        require(len(xs) > 0, 'Ảnh rỗng sau crop: ' + iid)
        image = Image.fromarray(a[ys.min():ys.max()+1, xs.min():xs.max()+1])
        side = max(image.size)
        image = ImageOps.pad(image, (side, side), color=(0, 0, 0))
        a = np.asarray(image.resize((CFG['input_size'],) * 2, Image.Resampling.BILINEAR)).copy()
        require(a.dtype == np.uint8 and a.shape == (CFG['input_size'], CFG['input_size'], 3),
                'Cache RGB sai shape/dtype: ' + iid)
        return iid, path, a

    # Chỉ có tối đa num_workers tác vụ tiền xử lý đồng thời;
    # tránh ThreadPoolExecutor.map gửi toàn bộ hàng nghìn ảnh vào hàng đợi RAM.
    from collections import deque
    count, volume = 0, 0
    worker_count = max(1, CFG['num_workers'])
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        queue = deque()
        it = iter(pending)
        for _ in range(min(worker_count, len(pending))):
            queue.append(pool.submit(read_image, next(it)))
        while queue:
            iid, path, a = queue.popleft().result()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.npy.tmp')
            with open(temporary, 'wb') as stream:
                np.save(stream, a, allow_pickle=False)
            os.replace(temporary, path)
            CACHE[iid] = str(path)
            count += 1
            volume += a.nbytes
            del a
            next_item = next(it, None)
            if next_item is not None:
                queue.append(pool.submit(read_image, next_item))
    LOG.info('Disk cache: vừa thêm %d ảnh (%.2f GiB); phiên này đã lập chỉ mục %d ảnh. %s',
             count, volume/1024**3, len(CACHE), memory_report())

class FundusDataset(Dataset):
    def __init__(self, ids, s0, training=False):
        self.ids = list(ids)
        self.labels = s0['images'].loc[ids].grade.to_numpy(dtype=np.int64)
        self.images = [CACHE[iid] for iid in ids]  # đường dẫn .npy, không phải mảng ảnh RAM
        self.training = training
        self.normalize = transforms.Normalize(CFG['normalization_mean'], CFG['normalization_std'])
    def __len__(self): return len(self.ids)
    def __getitem__(self, item):
        j, epoch = item
        iid = self.ids[j]
        rgb = np.load(self.images[j], mmap_mode='r', allow_pickle=False)
        image = Image.fromarray(rgb)  # một ảnh uint8; chỉ chuyển thành tensor lúc dùng
        if self.training:
            seed = int(hashlib.sha256(f'{RUN_SEED}:{epoch}:{iid}'.encode()).hexdigest()[:16], 16)
            rnd = random.Random(seed)
            if rnd.random() < CFG['hflip_p']: image = ImageOps.mirror(image)
            if rnd.random() < CFG['vflip_p']: image = ImageOps.flip(image)
            image = image.rotate(rnd.uniform(-CFG['rotation_degrees'], CFG['rotation_degrees']), resample=Image.Resampling.BILINEAR)
            image = ImageEnhance.Brightness(image).enhance(rnd.uniform(1-CFG['brightness'], 1+CFG['brightness']))
            image = ImageEnhance.Contrast(image).enhance(rnd.uniform(1-CFG['contrast'], 1+CFG['contrast']))
        return self.normalize(transforms.functional.to_tensor(image)), int(self.labels[j]), iid
def decoded_predictions(p,method=None):
    p=np.asarray(p)
    # Sum the tail directly: avoids cancellation from 1-CDF near 0.5.
    return (np.cumsum(p[:,::-1],axis=1)[:,::-1][:,1:]>.5).sum(1) if method=='CORN' else p.argmax(1)
def metric_from_cm(cm):
    cm=np.asarray(cm,dtype=float);n=cm.sum()
    if n==0:return {'n':0,'QWK':None,'Macro_F1':None,'Accuracy':None,'MAE':None,'far_error':None}
    true=cm.sum(1);pred=cm.sum(0);tp=cm.diagonal();idx=np.arange(K)
    dist=np.abs(idx[:,None]-idx[None,:]);weights=dist**2
    expected=np.outer(true,pred)/n;den=(weights*expected).sum()
    precision=np.divide(tp,pred,out=np.zeros(K),where=pred>0)
    recall=np.divide(tp,true,out=np.zeros(K),where=true>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(K),where=precision+recall>0)
    return {'n':int(n),'QWK':float(1-(weights*cm).sum()/den) if den>0 else None,
        'Accuracy':float(tp.sum()/n),'Balanced_Accuracy':float(recall[true>0].mean()),
        'Macro_F1':float(f1.mean()),'Weighted_F1':float((f1*true).sum()/n),
        'Macro_Precision':float(precision.mean()),'Macro_Recall':float(recall.mean()),
        'MAE':float((dist*cm).sum()/n),'RMSE':float(np.sqrt((weights*cm).sum()/n)),
        'far_error':float(cm[dist>=2].sum()/n),'Recall_3':float(recall[3]) if true[3]>0 else None,
        'Recall_4':float(recall[4]) if true[4]>0 else None,
        'confusion_matrix':cm.astype(int).tolist(),
        'confusion_matrix_row_normalized':np.divide(cm,true[:,None],out=np.zeros_like(cm),where=true[:,None]>0).tolist(),
        'per_class':{str(i):{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(true[i])} for i in range(K)}}

def metrics(y,p,pred=None,method=None):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=np.float64)
    require(p.shape==(len(y),K) and np.isfinite(p).all(),'Probability shape/finite sai')
    require((p>=-1e-8).all() and np.allclose(p.sum(1),1,atol=1e-5),'Probability không hợp lệ')
    pred=decoded_predictions(p,method) if pred is None else np.asarray(pred,dtype=int)
    require(pred.shape==(len(y),) and ((pred>=0)&(pred<K)).all(),'Prediction shape/range sai')
    cm=np.bincount(y*K+pred,minlength=K*K).reshape(K,K)
    result=metric_from_cm(cm)
    if not len(y):return result
    conf=p[np.arange(len(y)),pred];correct=pred==y;bin_id=np.minimum((conf*15).astype(int),14)
    ece=0;bins=[]
    for b in range(15):
        ix=bin_id==b;count=int(ix.sum())
        acc=float(correct[ix].mean()) if count else None;confidence=float(conf[ix].mean()) if count else None
        if count:ece+=count/len(y)*abs(acc-confidence)
        bins.append({'bin':b,'n':count,'accuracy':acc,'confidence':confidence})
    target=y[:,None]<=np.arange(K-1)
    result.update({'NLL':float(-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()),
        'ECE15':float(ece),'RPS':float(((p.cumsum(1)[:,:-1]-target)**2).mean()),
        'Brier':float(((p-np.eye(K)[y])**2).sum(1).mean()),'calibration_bins':bins})
    return result

def scaled_probs(p,t):
    lp=np.log(np.asarray(p,dtype=float).clip(1e-15))/t;lp-=lp.max(1,keepdims=True)
    exp=np.exp(lp);return exp/exp.sum(1,keepdims=True)

def fit_temperature(y,p):
    result=minimize_scalar(lambda logt:metrics(y,scaled_probs(p,np.exp(logt)))['NLL'],bounds=(-4,4),method='bounded')
    require(result.success and np.isfinite(result.fun),'Temperature fit failed')
    t=float(np.exp(result.x))
    # T=1 thuộc miền tìm kiếm; không chấp nhận nghiệm tệ hơn gốc.
    return t if result.fun<=metrics(y,p)['NLL'] else 1.0

def decision(history,vm,best):
    previous = [h['validation']['QWK'] for h in history[-2:]]
    score = float(np.mean(previous + [vm['QWK']]))
    candidate = (score, -vm['NLL']); improved = candidate > best
    return candidate,improved
