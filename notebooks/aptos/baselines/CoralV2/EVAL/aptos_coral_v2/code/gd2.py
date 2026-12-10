# Dependencies, môi trường và cấu hình giao thức
from __future__ import annotations
import argparse, contextlib, csv, fcntl, gc, hashlib, io, json, logging, math, os
import re, platform, random, shutil, subprocess, sys, tempfile, time, traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import psutil
import torch
import torchvision
from PIL import Image, ImageOps, ImageEnhance
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms

K = 5
LOG = logging.getLogger("gd2")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
PROTOCOL_REF = "Review-2026-12-06 – QĐ36 (CORAL v2)"
GIT_COMMIT = None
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

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False), encoding='utf8')
    os.replace(temporary, path)

def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary); os.replace(temporary, path)

def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with open(temporary, 'wb') as f: np.savez_compressed(f, **arrays)
    os.replace(temporary, path)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}

def configure(config):
    global C, OUT, DATA_ROOT, S0_ROOT, CFG, DISK_CACHE_ROOT, WEIGHTS_PATH, DEVICE, RUN_SEED, PROTOCOL, GIT_COMMIT
    C = config
    OUT = Path(C['OUTPUT_ROOT']).resolve()
    DATA_ROOT, S0_ROOT = C['DATA_ROOT'], C['S0_ROOT']
    DISK_CACHE_ROOT, WEIGHTS_PATH = C['CACHE_ROOT'], C['WEIGHTS_PATH']
    CFG = dict(input_size=384, crop_threshold=8, hflip_p=.5, vflip_p=.5, rotation_degrees=15.,
               brightness=.1, contrast=.1, normalization_mean=[.485,.456,.406],
               normalization_std=[.229,.224,.225], batch_size=C['BATCH_SIZE'], num_workers=C['NUM_WORKERS'],
               epochs=C['MAX_EPOCHS'], patience=C['PATIENCE'], lr=.0001, weight_decay=.0001,
               scheduler_factor=.5, scheduler_patience=3, amp=True, grad_clip_norm=5.)
    require([C['BATCH_SIZE'],C['MAX_EPOCHS'],C['PATIENCE']]==[32,50,10], 'Protocol requires batch32 / 50 epochs / patience10')
    require(C['METHODS']==['CORAL'] and C['SEEDS']==[42,43,44], 'QĐ36 requires CORAL only and seeds 42,43,44')
    require(C['NUM_WORKERS']>=0 and C['SESSION_HOURS']*60>C['STOP_MARGIN_MINUTES']>=0,'Invalid session settings')
    require(C['GPU_MODE'] in ('AUTO','SINGLE','DUAL'), 'GPU_MODE must be AUTO, SINGLE or DUAL')
    RUN_SEED, DEVICE = 42, torch.device('cpu')
    GIT_COMMIT = C.get('CODE_COMMIT')
    # N42: do not invalidate training identity on analysis/report edits.
    train_hash = Path(__file__).with_name('training_code.sha256').read_text(encoding='ascii').strip()
    require(re.fullmatch(r'[0-9a-f]{64}',train_hash) is not None,'Invalid training code hash')
    PROTOCOL = digest(dict(source=train_hash, config=CFG, grid={'CORAL':grids()['CORAL']}, seeds=C['SEEDS'],
                            protocol=PROTOCOL_REF, frozen_bn=True))

# Đọc và kiểm toán S0-v1.0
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

    require(
            manifest.get('status') == 'approved_frozen'
            and manifest.get('official') is True
            and bool(manifest.get('advisor_approval_ref')),
            'S0 chưa được phê duyệt theo QĐ24'
        )

    split_hash = sha_file(root / 'splits/splits.json')
    require(split_hash == manifest['splits_json_sha256'], 'S0 split khác manifest')
    require(split_hash == 'd53328d2a012c6b32d658b89494092b5deaf27b90258191362dc1695394e27ca', 'Không phải split S0-v1.0 được duyệt QĐ24')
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
    require(len(eligible) == 3583 == manifest['eligible_images'], 'Số ảnh eligible sai')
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

# Dataset, augmentation, sampler và cache
def preprocess(image):
    rgb = np.asarray(image.convert('RGB'))
    ys, xs = np.where(rgb.max(2) > CFG['crop_threshold'])
    require(xs.size > 0, 'Empty crop')
    patch = Image.fromarray(rgb[ys.min():ys.max()+1, xs.min():xs.max()+1])
    square = ImageOps.pad(patch, (max(patch.size),)*2, color=(0,0,0))
    return np.array(square.resize((384,384), Image.Resampling.BILINEAR))

def cache_path(s0, iid):
    require(iid.replace('_','').replace('-','').isalnum(), 'Invalid image ID')
    return Path(DISK_CACHE_ROOT) / s0['summary']['split_sha256'] / 'rgb384-v1' / iid[:2] / (iid+'.npy')

def build_cache(ids, s0):
    # Only the coordinator writes. Verify PNG bytes against the S0 inventory.
    def prepare(iid):
        path = cache_path(s0, iid)
        png = Path(DATA_ROOT) / 'train_images' / (iid+'.png')
        require(sha_file(png) == s0['images'].at[iid,'source_file_sha256'], 'PNG checksum: '+iid)
        if path.is_file() and path.with_suffix('.sha256').is_file() and sha_file(path)==path.with_suffix('.sha256').read_text():
            return
        with Image.open(png) as image:
            rgb = preprocess(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.save(stream,rgb,allow_pickle=False)
        os.replace(tmp,path)
        path.with_suffix('.sha256').write_text(sha_file(path))
    with ThreadPoolExecutor(max_workers=max(1,CFG['num_workers'])) as pool:
        for _ in pool.map(prepare,sorted(set(ids))):
            pass

class RetinaDataset(Dataset):
    def __init__(self, ids, s0, training=False):
        self.ids = list(ids)
        self.labels = s0['images'].loc[self.ids].grade.to_numpy(dtype=np.int64)
        self.paths = [cache_path(s0,i) for i in self.ids]
        self.seed, self.training = RUN_SEED, training
        self.normalize = transforms.Normalize(CFG['normalization_mean'],CFG['normalization_std'])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        j, epoch = item
        iid = self.ids[j]
        image = Image.fromarray(np.load(self.paths[j], mmap_mode='r',allow_pickle=False))
        if self.training:
            token = hashlib.sha256(f'{self.seed}:{epoch}:{iid}'.encode()).hexdigest()[:16]
            rnd = random.Random(int(token,16))
            if rnd.random()<.5: image = ImageOps.mirror(image)
            if rnd.random()<.5: image = ImageOps.flip(image)
            image = image.rotate(rnd.uniform(-15,15),resample=Image.Resampling.BILINEAR)
            image = ImageEnhance.Brightness(image).enhance(rnd.uniform(.9,1.1))
            image = ImageEnhance.Contrast(image).enhance(rnd.uniform(.9,1.1))
        return self.normalize(transforms.functional.to_tensor(image)), int(self.labels[j]), iid

class Batches(Sampler):
    def __init__(self, labels, training, oversample):
        require(training or not oversample, 'Oversampling is Train-only')
        self.n = len(labels)
        self.epoch, self.seed, self.training = 0, RUN_SEED, training
        self.weights = None
        if oversample:
            weight = 1 / np.bincount(labels,minlength=K)[labels]
            self.weights = weight / weight.sum()

    def __len__(self):
        return math.ceil(self.n / CFG['batch_size'])

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.weights is not None:
            order = rng.choice(self.n,self.n,replace=True,p=self.weights)
        elif self.training:
            order = rng.permutation(self.n)
        else:
            order = np.arange(self.n)
        for i in range(0,self.n,CFG['batch_size']):
            yield [(int(j),self.epoch) for j in order[i:i+CFG['batch_size']]]

def loader(s0, fold, partition, method):
    data = RetinaDataset(fold[partition],s0,partition=='train')
    batches = Batches(data.labels,data.training,data.training and method=='CE_OVERSAMPLING')
    n = min(CFG['num_workers'], os.cpu_count() or 1)
    opts = dict(prefetch_factor=1,timeout=180,multiprocessing_context='fork') if n else {}
    return DataLoader(data,batch_sampler=batches,num_workers=n,pin_memory=False,
                      generator=torch.Generator().manual_seed(RUN_SEED),**opts)

# ResNet50 V2 và head CORAL
class GlobalAvgPool(nn.Module):
    def forward(self, x): return x.mean(dim=(2, 3), keepdim=True)

def pretrained_state():
    # Chỉ đọc weights một lần vào RAM; không dò Input hay đổi sang weights ngẫu nhiên.
    path = Path(WEIGHTS_PATH) if WEIGHTS_PATH else Path(torch.hub.get_dir()) / 'checkpoints/resnet50-11ad3fa6.pth'
    if not path.is_file():
        require(WEIGHTS_PATH is None, 'Thiếu WEIGHTS_PATH: ' + str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.hub.download_url_to_file(models.ResNet50_Weights.IMAGENET1K_V2.url,
                str(path), hash_prefix='11ad3fa6', progress=False)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise RuntimeError('Cần Internet Kaggle hoặc WEIGHTS_PATH tới ResNet50 ImageNet-1K V2.') from exc
    require(sha_file(path).startswith('11ad3fa6'), 'Pretrained không đúng ResNet50 ImageNet-1K V2')
    return torch.load(path, map_location='cpu', weights_only=True)

def train_mode(model, frozen):
    model.train()
    if frozen:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm): module.eval()

def coral_prior_bias(counts):
    counts=np.asarray(counts,dtype=np.float64)
    require(counts.shape==(K,) and np.isfinite(counts).all() and (counts>0).all(), 'CORAL requires all train classes')
    tail=np.cumsum(counts[::-1])[::-1][1:]/counts.sum()
    return torch.logit(torch.tensor(tail,dtype=torch.float64)).float()

def coral_head_of(model):
    return model.fc if hasattr(model,'fc') else model

def initialize_coral(model,counts):
    head=coral_head_of(model)
    with torch.no_grad(): head.bias.copy_(coral_prior_bias(counts).to(head.bias))
    return head.bias.detach().cpu().tolist()

def optimizer_bundle(model,method=None,hp=None):
    groups=model.parameters()
    if method=='CORAL':
        b=coral_head_of(model).bias
        m=float(hp['bias_lr_mult'])
        require(m in (1/3,1,10,100,300), 'Invalid CORAL bias LR multiplier')
        groups=[{'params':[p for p in model.parameters() if p is not b]},
                {'params':[b],'lr':CFG['lr']*m,'weight_decay':0.0}]
    opt = torch.optim.AdamW(groups, lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max',
        factor=CFG['scheduler_factor'], patience=CFG['scheduler_patience'])
    return opt, scheduler, torch.amp.GradScaler('cuda', enabled=CFG['amp'] and DEVICE.type == 'cuda')

class CoralHead(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.score = nn.Linear(features, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(3, -1, -1, dtype=torch.float32) / 4)

    def forward(self, features):
        return self.score(features) + self.bias

def make_model(method, weights):
    net = models.resnet50(weights=None)
    net.load_state_dict(weights)
    net.avgpool = GlobalAvgPool()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(RUN_SEED + 137)
        net.fc = CoralHead(net.fc.in_features) if method == 'CORAL' else nn.Linear(net.fc.in_features, K)
    return net.to(DEVICE)

# Chín hàm loss (theo từng ảnh)
def grade_axis(z):
    return torch.arange(K,device=z.device,dtype=z.dtype)

def gaussian_target(distance,sigma):
    return torch.exp(-distance.square() / (2*sigma**2)) / (sigma*math.sqrt(2*math.pi))

def sord_target(distance,q,s):
    return (-s*distance.pow(q)).softmax(1)

def per_image(method,z,y,hp,prior):
    # Promote AMP outputs to FP32; preserve float64 for gradcheck.
    if z.dtype in (torch.float16,torch.bfloat16):
        z = z.float()
    if method=='CORAL':
        levels = y[:,None] > torch.arange(K-1,device=z.device)
        return F.binary_cross_entropy_with_logits(z,levels.to(z.dtype),reduction='none').sum(1)
    if method=='LOGIT_ADJUSTMENT':
        return F.cross_entropy(z + hp['tau'] * prior.to(z).log(),y,reduction='none')
    logp = z.log_softmax(1)
    ce = -logp.gather(1,y[:,None]).squeeze(1)
    if method=='CE_OVERSAMPLING': return ce
    if method=='FOCAL':
        miss = -torch.expm1(-ce)
        safe = torch.where(miss>0,miss,torch.ones_like(miss))
        return torch.where(miss>0,safe.pow(hp['gamma'])*ce,ce*0)
    p = logp.exp()
    c = grade_axis(z)
    distance = (c - y[:,None]).abs()
    if method=='NULS': return -(gaussian_target(distance,hp['sigma'])*logp).sum(1)
    if method=='SORD': return -(sord_target(distance,**hp)*logp).sum(1)
    if method=='CE_CS': return ce + hp['lambda']*(p*(distance/(K-1)).square()).sum(1)
    if method=='CDW_CE':
        # log(1-p_c) = logsumexp(z excluding c) - logsumexp(z).
        # Avoid log(0) and cancellation when AMP logits strongly saturate.
        other = z[:,None,:].expand(-1,K,-1).masked_fill(torch.eye(K,device=z.device,dtype=torch.bool),-torch.inf)
        neglog1mp = F.softplus(z-other.logsumexp(2))
        return (distance.pow(hp['alpha'])*neglog1mp).sum(1)
    if method=='MEAN_VARIANCE':
        mean = (c*p).sum(1)
        variance = ((c-mean[:,None]).square()*p).sum(1)
        return ce + .5*hp['lambda1']*(mean-y).square() + hp['lambda2']*variance
    raise ValueError(method)

def train_prior(s0, fold):
    labels = s0['images'].loc[fold['train']].grade
    counts = np.bincount(labels,minlength=K)
    require((counts>0).all(),'Missing training class')
    return torch.tensor(counts/counts.sum(),dtype=torch.float32,device=DEVICE), counts.tolist()

# Lưới GĐ2 và mở biên
def grids():
    def single(key,values):
        return [{key:v} for v in values]
    return {
        'CE_OVERSAMPLING':[{}],
        'FOCAL':single('gamma',[.5,1,2,3,5]),
        'LOGIT_ADJUSTMENT':single('tau',[.5,1,1.5,2]),
        'NULS':single('sigma',[.5,.6,.7,.8,.9,1.]),
        'SORD':[dict(q=q,s=s) for q in (1,2) for s in (.5,1,2)],
        'CE_CS':single('lambda',[.1,.3,1,3,10]),
        'CORAL':single('bias_lr_mult',[1,10,100]),
        'CDW_CE':single('alpha',[1,1.5,2,3,5,7]),
        'MEAN_VARIANCE':[dict(lambda1=a,lambda2=b) for a,b in
                         ((.1,.025),(.1,.05),(.2,.025),(.2,.05),(.3,.05),(.4,.1))]
    }

def extension(method,hp):
    if not hp: return None
    grid = grids()[method]
    axis = next(iter(hp)) if len(hp)==1 else C['BOUNDARY_AXES'][method]
    if axis is None:
        if any(hp[k] in (min(p[k] for p in grid),max(p[k] for p in grid)) for k in hp):
            raise ValueError('Chốt BOUNDARY_AXES trước tuning: '+method)
        return None
    require(axis in hp,'Invalid approved boundary axis')
    values = [p[axis] for p in grid]
    v = hp[axis]
    if v==min(values): return {**hp,axis:v/3}
    if v==max(values): return {**hp,axis:v*3}
    return None

# Bộ kiểm thử CPU và compatibility
def formula_reference(m,z,y,hp,prior):
    # Independent scalar evaluation in float64. Rows include both endpoint grades.
    out=[]
    for row,g in zip(z,y):
        if m=='CORAL':
            out.append(np.sum([np.logaddexp(0,x)-int(g>j)*x for j,x in enumerate(row)]))
            continue
        p=softmax(row)
        cats=np.arange(5)
        d=abs(cats-g)
        ce=-math.log(p[g])
        if m=='CE_OVERSAMPLING':loss=ce
        elif m=='FOCAL':loss=(1-p[g])**hp['gamma']*ce
        elif m=='LOGIT_ADJUSTMENT':loss=-math.log(softmax(row+hp['tau']*np.log(prior))[g])
        elif m=='NULS':
            from scipy.stats import norm
            loss=-np.dot(norm.pdf(cats,loc=g,scale=hp['sigma']),np.log(p))
        elif m=='SORD':loss=-np.dot(softmax(-hp['s']*d**hp['q']),np.log(p))
        elif m=='CE_CS':loss=ce+hp['lambda']*sum(p[c]*((c-g)/4)**2 for c in cats)
        elif m=='CDW_CE':loss=-sum(abs(int(c)-g)**hp['alpha']*math.log1p(-p[c]) for c in cats if c!=g)
        elif m=='MEAN_VARIANCE':
            mu=sum(c*p[c] for c in cats)
            loss=ce+hp['lambda1']/2*(mu-g)**2+hp['lambda2']*sum(p[c]*(c-mu)**2 for c in cats)
        else:raise ValueError(m)
        out.append(loss)
    return np.array(out)

def run_tests():
    import importlib.util
    import unittest
    from unittest.mock import patch
    from contextlib import ExitStack
    oracle_spec=importlib.util.spec_from_file_location('mvp_oracle',Path(__file__).with_name('mvp_oracle.py'))
    oracle=importlib.util.module_from_spec(oracle_spec)
    oracle_spec.loader.exec_module(oracle)
    prior=torch.tensor([.4,.1,.2,.1,.2],dtype=torch.double)
    y=torch.tensor([0,2,4])
    def inputs(m):
        return torch.linspace(-1.7,2.3,12 if m=='CORAL' else 15,dtype=torch.double).reshape(3,-1).requires_grad_()
    def test_method(m,kind):
        z=inputs(m)
        if kind=='reference':
            for h in grids()[m]:
                got=per_image(m,z,y,h,prior)
                ref=formula_reference(m,z.detach().numpy(),y.tolist(),h,prior.numpy())
                np.testing.assert_allclose(got.detach().numpy(),ref,atol=1e-11)
                np.testing.assert_allclose(got.mean().item(),ref.mean(),atol=1e-11)
        elif kind=='gradcheck':
            h=grids()[m][0]
            assert torch.autograd.gradcheck(lambda x:per_image(m,x,y,h,prior).mean(),(z,),atol=1e-6)
        else:
            with torch.no_grad():
                z.zero_()
                z[0,0]=1000
                z[-1,0]=-1000
            loss=per_image(m,z,y,grids()[m][0],prior)
            grad,=torch.autograd.grad(loss.sum(),z)
            assert torch.isfinite(loss).all() and torch.isfinite(grad).all()
    suite=unittest.TestSuite()
    names={}
    def case(name,fn):
        t=unittest.FunctionTestCase(fn,description=name)
        names[t]=name
        suite.addTest(t)
    for m in grids():
        for kind in ('reference','gradcheck','extreme'):
            case(m+'/'+kind,lambda m=m,k=kind:test_method(m,k))

    def calibration_decode():
        z=np.array([[2.,1.,0.,-1.],[-1.,-2.,-3.,-4.]])
        p,pred=decode('CORAL',z)
        np.testing.assert_array_equal(pred,[2,0])
        np.testing.assert_allclose(p.sum(1),1)
        val=dict(y=np.array([2,0]),logits=z,p=p)
        t=calibrate('CORAL',val)
        pp,yp=decode('CORAL',z,t)
        assert metrics(val['y'],pp,yp)['NLL']<=metrics(val['y'],p,pred)['NLL']+1e-12
        p_cross,pred_cross = decode('CORAL',z[:,::-1])
        assert np.isfinite(p_cross).all() and (p_cross>=0).all()
        np.testing.assert_allclose(p_cross.sum(1),1,atol=1e-12)
        np.testing.assert_array_equal(pred_cross,(expit(z[:,::-1])>.5).sum(1))
        head=CoralHead(6)
        assert sum(t.numel() for t in head.parameters())==6+4
        torch.testing.assert_close(head(torch.ones(2,6))-head.bias,head.score(torch.ones(2,6)).expand(-1,4))
        a=inputs('LOGIT_ADJUSTMENT').detach().numpy()
        np.testing.assert_allclose(decode('LOGIT_ADJUSTMENT',a)[0],softmax(a,axis=1))
    case('CORAL/head_decoder_monotonic_temperature_and_LA_raw',calibration_decode)

    def coral_author_golden():
        # CORAL author example from Raschka Research Group's coral-pytorch/losses.py:
        # https://github.com/Raschka-research-group/coral-pytorch/blob/main/coral_pytorch/losses.py
        logits=torch.tensor([[2.1,1.8,-2.1,-1.8],[1.9,-1.,-1.5,-1.3],
                             [1.9,1.8,1.7,1.6]],dtype=torch.float64)
        levels=torch.tensor([[1,1,0,0],[1,0,0,0],[1,1,1,1]],dtype=torch.float64)
        author=-(F.logsigmoid(logits)*levels+
                 (F.logsigmoid(logits)-logits)*(1-levels)).sum(1)
        ours=per_image('CORAL',logits,torch.tensor([2,1,4]),{},prior)
        torch.testing.assert_close(ours,author,atol=1e-12,rtol=0)
        np.testing.assert_allclose(author.mean().item(),0.6920385280374086,atol=1e-12)
    case('CORAL/author_pytorch_golden_loss',coral_author_golden)

    def targets():
        d=torch.tensor([[0.,1.,2.,3.,4.]])
        t=gaussian_target(d,.5)
        assert abs(t.sum().item()-1)>1e-3
        torch.testing.assert_close(sord_target(d,2,1).sum(1),torch.ones(1))
        np.testing.assert_array_equal((d/4).square().numpy(),[[0,1/16,4/16,9/16,1]])
        z=inputs('FOCAL')
        torch.testing.assert_close(per_image('FOCAL',z,y,{'gamma':0},prior),F.cross_entropy(z,y,reduction='none'))
    case('Gaussian_SORD_cost_matrix_focal_zero',targets)

    def sampler_test():
        labels=np.array([0]*32+[1]*8+[2]*4+[3]*2+[4])
        s=Batches(labels,True,True)
        np.testing.assert_allclose(np.bincount(labels,weights=s.weights),np.full(5,.2))
        batches=list(s)
        assert batches==list(s) and len(batches)==math.ceil(len(labels)/32)
        indices=[i for b in batches for i,e in b]
        assert len(indices)==len(labels) and min(indices)>=0 and max(indices)<len(labels)
        s.epoch=1
        assert list(s)!=batches
        with np.testing.assert_raises(RuntimeError):Batches(labels,False,True)
        ids=list('abcdefg')
        dummy={'images':pd.DataFrame({'grade':[0,1,2,3,4,4,4]},index=ids)}
        pi,_=train_prior(dummy,{'train':ids[:5],'test':ids[5:]})
        torch.testing.assert_close(pi,torch.full((5,),.2))
    case('sampler_train_only_epoch_counts_and_train_prior',sampler_test)

    def config_test():
        g=grids()
        assert [len(x) for x in g.values()]==[1,5,4,6,6,5,3,6,6]
        js=trials('CORAL')
        assert len({j['run_id'] for j in js})==len(js)==3
        lock={'choices':{m:{'job':{'hp':v[0]}} for m,v in g.items()},'lock_hash':'test'}
        es=eval_jobs(lock)
        assert len({j['run_id'] for j in js+es})==18
        assert sum(j['seed']==42 and j['fold']==0 for j in es)==1
        assert extension('FOCAL',{'gamma':5})=={'gamma':15}
        assert extension('FOCAL',{'gamma':2}) is None
        assert extension('CORAL',{'bias_lr_mult':1})=={'bias_lr_mult':1/3}
        assert extension('CORAL',{'bias_lr_mult':10}) is None
        assert extension('CORAL',{'bias_lr_mult':100})=={'bias_lr_mult':300}
    case('grid_unique_ids_15_eval_1_reused',config_test)

    def metric_compat():
        rng=np.random.default_rng(15)
        yv=np.tile(np.arange(5),8)
        history=[]
        b=(-math.inf,-math.inf)
        for i in range(6):
            z=rng.normal(size=(40,5)).astype('f')
            p,pred=decode('CE_CS',z)
            ref=oracle.metrics(yv,torch.tensor(z).softmax(1).numpy())
            val=metrics(yv,p,pred)
            assert val==ref
            assert calibrate('CE_CS',dict(y=yv,p=p))==oracle.fit_temperature(yv,p)
            actual=checkpoint_decision(history,val,b)
            assert actual==oracle.decision(history,ref,b)
            if actual[1]:b=actual[0]
            history.append(dict(validation=val))
        h=[dict(validation={'QWK':.5})]*2
        for nll,best,expected in [(1.,(.5,-2),True),(1.,(.5,-1.),False)]:
            assert checkpoint_decision(h,dict(QWK=.5,NLL=nll),best)[1] is expected
    case('MVP/logits_all_metrics_temperature_checkpoint_and_ties',metric_compat)

    def images_compat(actual=False):
        global RUN_SEED
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            base=Path(DATA_ROOT)
            iid='000c1434d8d7' if actual else 'unit001'
            if actual and not (base/'train_images'/(iid+'.png')).exists():
                raise unittest.SkipTest('Attach APTOS source image for real-image comparison')
            if not actual:
                base=root/'input'
                (base/'train_images').mkdir(parents=True)
                a=np.zeros((101,129,3),dtype=np.uint8)
                a[5:90,12:112]=np.random.default_rng(10).integers(0,256,(85,100,3),dtype=np.uint8)
                Image.fromarray(a).save(base/'train_images'/(iid+'.png'))
            s0=dict(images=pd.DataFrame({'grade':[2],'source_file_sha256':[sha_file(base/'train_images'/(iid+'.png'))]},index=[iid]),
                    summary=dict(split_sha256='test',dataset_fingerprint='test'))
            stack.enter_context(patch.dict(globals(),dict(DATA_ROOT=str(base),DISK_CACHE_ROOT=str(root/'new'))))
            oracle.DATA_ROOT,oracle.DISK_CACHE_ROOT,oracle.CFG=str(base),str(root/'old'),CFG.copy()
            oracle.CACHE={}
            oracle.preload([iid],s0)
            build_cache([iid],s0)
            np.testing.assert_array_equal(np.load(oracle.CACHE[iid]),np.load(cache_path(s0,iid)))
            for seed in [42,43,44]:
                RUN_SEED=oracle.RUN_SEED=seed
                for train in (False,True):
                    a,b=RetinaDataset([iid],s0,train),oracle.FundusDataset([iid],s0,train)
                    for ep in [0,3]:
                        x,l,i=a[0,ep]
                        v,ll,ii=b[0,ep]
                        assert torch.equal(x,v) and (l,i)==(ll,ii)
                        assert x.shape==(3,384,384)
    case('MVP/synthetic_PNG_cache_tensor_augmentation_3_seeds',images_compat)
    case('MVP/APTOS_PNG_cache_tensor_augmentation_3_seeds',lambda:images_compat(True))
    def partitions():
        if not (Path(S0_ROOT)/'splits/splits.json').exists() or not (Path(DATA_ROOT)/'train.csv').exists():
            raise unittest.SkipTest('Attach S0 and train.csv to check 15 real partitions')
        oracle.S0_ROOT,oracle.DATA_ROOT=S0_ROOT,DATA_ROOT
        a,b=load_s0(),oracle.load_s0()
        assert a['folds']==b['folds'] and a['eligible']==b['eligible'] and len(a['eligible'])==3583
    case('MVP/S0_15_partitions_ordered_IDs',partitions)

    def state_test():
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp); ident=dict(seed=42,fold=0)
            seed_all(42)
            model=nn.Sequential(nn.Dropout(.15),nn.Linear(4,5))
            opt,sch,scaler=optimizer_bundle(model)
            def step():
                x=torch.randn(7,4)
                opt.zero_grad()
                loss=model(x).square().mean()
                loss.backward()
                opt.step()
                sch.step(float(loss.detach()))
            step()
            save_epoch(path,ident,model,opt,sch,scaler,[dict(epoch=0)],(.4,-1.),0,0,True)
            # Simulate crash after candidate write but before last commit.
            old=checked_state(path/'best.pt',ident)
            atomic_torch(path/'candidate.pt',dict(old,epoch=1,best_epoch=1))
            step()
            expected=[p.detach().clone() for p in model.parameters()]
            draws=(random.random(),np.random.rand(),torch.rand(2))
            restore_epoch(path,ident,model,opt,sch,scaler)
            assert not (path/'candidate.pt').exists()
            step()
            for p,q in zip(model.parameters(),expected):assert torch.equal(p,q)
            assert random.random()==draws[0] and np.random.rand()==draws[1] and torch.equal(torch.rand(2),draws[2])
            with np.testing.assert_raises(RuntimeError):checked_state(path/'last.pt',{'seed':43})
    case('epoch_resume_exact_parameters_rng_and_crash_window',state_test)

    def statistical_test():
        np.testing.assert_allclose(holm([.04,.001,.02]),[.04,.003,.04])
        yv=np.tile(np.arange(5),6)
        p=np.array([[yv]*3,[yv]*3])
        pts,b=bootstrap_scores(yv,p,20)
        assert (pts[:,:,0]==1).all() and (b[:,0]==b[:,1]).all()
        np.testing.assert_allclose(pts[0,0],[1,1,0])
    case('paired_bootstrap_shared_indices_Holm',statistical_test)

    def prior_and_optimizer():
        counts=[50,10,20,10,10]
        head=CoralHead(6)
        score_before=head.score.weight.detach().clone()
        initial=initialize_coral(head,counts)
        torch.testing.assert_close(head.bias.sigmoid(),torch.tensor([.5,.4,.2,.1]))
        assert torch.equal(score_before,head.score.weight)
        for m in (1/3,1,10,100,300):
            opt,sched,_=optimizer_bundle(head,'CORAL',{'bias_lr_mult':m})
            assert len(opt.param_groups)==2
            assert opt.param_groups[1]['params'][0] is head.bias
            assert all(p is not head.bias for p in opt.param_groups[0]['params'])
            assert opt.param_groups[0]['lr']==CFG['lr'] and opt.param_groups[0]['weight_decay']==CFG['weight_decay']
            assert opt.param_groups[1]['lr']==CFG['lr']*m and opt.param_groups[1]['weight_decay']==0
            for _ in range(CFG['scheduler_patience']+2): sched.step(.5)
            np.testing.assert_allclose(opt.param_groups[1]['lr']/opt.param_groups[0]['lr'],m)
        with np.testing.assert_raises(RuntimeError):coral_prior_bias([50,0,20,10,20])
    case('QD36/train_prior_bias_and_optimizer_groups',prior_and_optimizer)
    case('QD36/other_18_loss_decoder_fixture_regression',regression_fixture)
    register_integration_tests(case,oracle)
    register_workflow_test(case)
    register_io_tests(case)
    report_path=OUT/'cpu_tests.json'
    torch.set_num_threads(1)
    tests=list(suite)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    bad={t:s for t,s in result.errors+result.failures}
    skips=dict(result.skipped)
    rows=[dict(name=names[t],status='FAIL' if t in bad else 'SKIP' if t in skips else 'PASS',
               detail=bad.get(t,skips.get(t,''))) for t in tests]
    atomic_json(report_path,dict(total=len(rows),passed=len(rows)-len(bad)-len(skips),skipped=len(skips),
                                failed=len(bad),torch=torch.__version__,tests=rows))
    require(result.wasSuccessful(),'CPU tests failed: '+str(report_path))

def register_integration_tests(case,oracle):
    from unittest.mock import patch
    def golden():
        z=torch.linspace(-1.7,2.3,15).reshape(3,5)
        for m,h in [('NULS',{'sigma':.5}),('CDW_CE',{'alpha':2})]:
            v=per_image(m,z,torch.tensor([0,2,4]),h,torch.full((5,),.2)).mean()
            np.testing.assert_allclose(v.item(),AUTHOR_GOLDENS[m],rtol=1e-6)
    case('authors/NULS_and_OLL2_executed_golden',golden)

    def tiny_job():
        # Actual train_job, checkpoint writer, skip verifier and eval path; a tiny CPU backbone.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ids=[f'id{i:02d}' for i in range(25)]
            fold=dict(fold=0,train=ids[:15],validation=ids[15:20],test=ids[20:])
            labels=pd.DataFrame({'grade':np.arange(25)%5},index=ids)
            s0=dict(images=labels,folds=[fold],summary=dict(split_sha256='unit-test'))
            reads=[]
            def fake_loader(s0,fold,partition,m):
                reads.append(partition)
                y=torch.tensor(s0['images'].loc[fold[partition]].grade.to_numpy())
                x=F.one_hot(y,num_classes=5).float()
                class SmallLoader:
                    batch_sampler=Batches(y.numpy(),partition=='train',False)
                    def __len__(self):return 1
                    def __iter__(self):yield x,y,tuple(fold[partition])
                return SmallLoader()
            with patch.dict(globals(),dict(OUT=root,CFG={**CFG,'epochs':2,'num_workers':0},
                                 C={**C,'DEADLINE':time.time()+300},
                                 pretrained_state=lambda:None,make_model=lambda m,w:nn.Linear(5,5),
                                 loader=fake_loader)):
                j=job('tune','FOCAL',0,42,dict(gamma=2),2)
                train_job(j,s0)
                assert completed(j,s0) and reads==['train','validation']
                unchanged=sha_file(folder(j)/'best.pt')
                train_job(j,s0)
                assert len(reads)==2
                lock=dict(lock_hash='unit',choices={'FOCAL':dict(job=j)})
                e=dict(job('eval','FOCAL',0,42,j['hp']),lock_hash='unit')
                train_job(e,s0,lock)
                assert completed(e,s0) and reads==['train','validation','test']
                assert read_json(folder(e)/'result.json')['reused']
                assert unchanged==sha_file(folder(j)/'best.pt')
                with np.testing.assert_raises(RuntimeError):train_job(job('tune','FOCAL',1,43,j['hp'],2),s0)
                (folder(e)/'test.npz').unlink()
                with np.testing.assert_raises(RuntimeError):completed(e,s0)
    case('CPU/tune_eval_reuse_skip_missing_artifacts_no_test_loader',tiny_job)

    def rank_ties():
        with tempfile.TemporaryDirectory() as tmp,patch.dict(globals(),dict(OUT=Path(tmp))):
            js=trials('FOCAL')[:3]
            for j,nll in zip(js,[1.2,.9,.9]):
                atomic_json(folder(j)/'result.json',dict(best_key=[.8,-nll],best_validation={'NLL':nll}))
            assert max(js,key=rank_trial)==js[1]
    case('trial_ties_validation_NLL_then_original_order',rank_ties)

    def bn_test():
        m=nn.Sequential(nn.BatchNorm2d(3),nn.AdaptiveAvgPool2d(1))
        train_mode(m,True)
        m(torch.randn(4,3,4,4)).sum().backward()
        assert m.training and not m[0].training and m[0].weight.grad is not None and not m[0].num_batches_tracked
    case('BN_frozen_trainable_affine',bn_test)

# Golden scalar outputs executed from authors' NULS / OLL2Trainer (CPU device substitution for OLL2).
AUTHOR_GOLDENS = {'NULS': 1.5920381546020508, 'CDW_CE': 5.497617244720459}

def register_workflow_test(case):
    from unittest.mock import patch
    def end_to_end():
        # Generate a complete tiny 5-fold S0 interface, train/finalize all jobs on CPU.
        # Dispatch is synchronous here; GPU preflight measures actual process concurrency.
        ids=np.array([f'x{i:03d}' for i in range(50)])
        y=np.arange(50)%5
        folds=[]
        for f in range(5):
            test=np.arange(50)//10==f
            val=np.arange(50)//10==(f+1)%5
            folds.append(dict(fold=f,test=ids[test].tolist(),validation=ids[val].tolist(),
                              train=ids[~(val|test)].tolist()))
        ac=pd.DataFrame({'size_group':np.where(np.arange(50)%3,'small','1050x1050'),
                         'acquisition_group':'mock'},index=ids)
        s0=dict(eligible=set(ids),images=pd.DataFrame({'grade':y},index=ids),folds=folds,acquisition=ac,
                masks=pd.DataFrame(dict(id_code=ids,unique_pixel_test_keep=True,phash4_filtered_test_keep=True)),
                summary=dict(split_sha256='qa-only'))
        def dl(s0,f,part,m):
            if part=='test':assert (OUT/'selection_lock_coral_v2.json').is_file()
            labels=torch.tensor(s0['images'].loc[f[part]].grade.to_numpy())
            class OneBatch:
                batch_sampler=Batches(labels.numpy(),part=='train',False)
                def __len__(self):return 1
                def __iter__(self):yield F.one_hot(labels,5).float(),labels,f[part]
            return OneBatch()
        def factory(m,w):
            return CoralHead(5) if m=='CORAL' else nn.Linear(5,5)
        def sync(js,devices,s0):
            for j in js:
                train_job(j,s0,verify_lock(s0) if j['stage']=='eval' else None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=dict(C,DEADLINE=time.time()+600,MVP_ROOTS={},BOUNDARY_AXES={'SORD':'s','MEAN_VARIANCE':'lambda2'},
                     SELECTION_LOCK_COMMIT='1'*40)
            with patch.dict(globals(),dict(OUT=root,C=cfg,CFG={**CFG,'epochs':1},pretrained_state=lambda:None,
                                           make_model=factory,loader=dl,dispatch=sync)):
                # Silence the 166-173 miniature runs while keeping exceptions in the test report.
                with contextlib.redirect_stdout(io.StringIO()):
                    tuning(s0,['cpu'])
                    lock=verify_lock(s0,deep=True)
                    data=evaluate(s0,['cpu'])
                a,b,preds=data
                assert np.array_equal(a,ids) and np.array_equal(b,y)
                frame=pd.read_csv(root/'summary/fold_seed_metrics.csv')
                assert len(frame.query("scale=='raw'"))==15
                assert set(frame.method)=={'CORAL'}
                assert len(list((root/'summary/oof').glob('CORAL_s*.npz')))==3
                for j in eval_jobs(lock):
                    rr=read_json(folder(j)/'result.json')
                    assert len(rr['coral_bias_initial'])==len(rr['coral_bias_best'])==4
                    if not rr['reused']:
                        hh=read_json(folder(j)/'history.json')
                        assert all(len(e['coral_bias'])==4 and e['coral_bias_lr']>0 for e in hh)
                assert sum(read_json(folder(j)/'result.json')['reused'] for j in eval_jobs(lock))==1
                # A changed lock must fail even if the incorrect choice is re-hashed.
                bad=json.loads(json.dumps(lock))
                bad['choices']['CORAL']['best_sha256']='bad'
                bad['lock_hash']=digest({k:v for k,v in bad.items() if k!='lock_hash'})
                atomic_json(root/'selection_lock_coral_v2.json',bad)
                with np.testing.assert_raises(RuntimeError):verify_lock(s0,deep=True)
    case('CPU/full_workflow_CORAL_15_evals_3_OOF_lock_and_reuse',end_to_end)

def register_io_tests(case):
    from unittest.mock import patch
    def scheduler_test():
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            script=root/'probe.py'
            script.write_text("""import json, os, sys, time
from pathlib import Path
p=Path(sys.argv[-1])
j=json.loads(p.read_text())
start=time.time()
time.sleep(.8 if j['trial']==0 else .06)
(p.parent/'probe.json').write_text(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'],os.getpid(),start,time.time()]))
""")
            with patch.dict(globals(),dict(OUT=root,__file__=str(script),C={**C,'DEADLINE':time.time()+60})):
                js=[job('bench','FOCAL',0,42,{},i) for i in range(3)]
                dispatch(js,['0','1'],{})
                rows=[read_json(folder(j)/'probe.json') for j in js]
                assert [r[0] for r in rows]==['0','1','1'] and len({r[1] for r in rows})==3
                assert max(rows[0][2],rows[1][2])<min(rows[0][3],rows[1][3])
                js=[job('bench','FOCAL',0,43,{},i) for i in [1,2]]
                dispatch(js,['0'],{})
                a,b=[read_json(folder(j)/'probe.json') for j in js]
                assert a[0]==b[0]=='0' and a[3]<=b[2]
    case('subprocess_scheduler_two_slots_dynamic_queue_and_single_slot',scheduler_test)

    def resume_mount():
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/'prior'
            dst=root/'new'
            src.mkdir()
            (src/'coral_v2_workspace.txt').write_text('aptos-coral-v2')
            file=src/'jobs'/'test'/'last.pt'
            file.parent.mkdir(parents=True)
            atomic_torch(file,dict(epoch=3))
            h=sha_file(file)
            with patch.dict(globals(),dict(OUT=dst,C={**C,'RESUME_ROOT':str(src)})):
                setup_output()
                new=dst/'jobs'/'test'/'last.pt'
                assert sha_file(new)==h
                atomic_torch(new,dict(epoch=4))
                setup_output()
                assert torch.load(new,weights_only=True)['epoch']==4 and sha_file(file)==h
    case('resume_root_atomic_import_preserves_newer_local_epoch',resume_mount)


# Frozen MVP loss/decoder definitions from aptos_mvp.ipynb, used only in CPU regression.
MVP_FIXTURE_SOURCE = "# 5. Losses: giữ nguyên công thức và tuning grid của notebook gốc.\ndef class_weights(counts,beta=0.999,sqrt=True,dtype=torch.float32):\n    n=torch.as_tensor(counts,dtype=torch.float64)\n    require(bool((n>0).all()),'Train fold thiếu class; không tự làm mượt count')\n    require(0<=beta<1,'beta ngoài [0,1)')\n    a=torch.ones_like(n) if beta==0 else (1-beta)/(-torch.expm1(n*math.log(beta)))\n    w=a.sqrt() if sqrt else a\n    return (len(n)*w/w.sum()).to(dtype)\n\ndef ordinal_parts(z,y):\n    logp=F.log_softmax(z,dim=1)\n    logq=torch.logcumsumexp(logp,1)[:,:-1]\n    logr=torch.logcumsumexp(logp.flip(1),1).flip(1)[:,1:]\n    t=y[:,None]<=torch.arange(z.shape[1]-1,device=z.device)[None,:]\n    o=-torch.where(t,logq,logr).mean(1)\n    # e = |CDF - t|, dùng xác suất phía sai tránh 1-exp(logq) bị cancellation.\n    e=torch.where(t,logr.exp(),logq.exp())\n    maximum=e.max(1,keepdim=True).values\n    scaled=e/maximum.clamp_min(torch.finfo(e.dtype).tiny)\n    neff=scaled.sum(1).square()/scaled.square().sum(1).clamp_min(torch.finfo(e.dtype).tiny)\n    neff=torch.where(maximum[:,0]==0,torch.ones_like(neff),neff).clamp(1,z.shape[1]-1)\n    d=(1+(neff-1)/(z.shape[1]-2))/2\n    emd=e.square().mean(1)\n    return logp,o,emd,d\n\ndef focal_vector(logp,y,w,gamma):\n    lp=logp.gather(1,y[:,None]).squeeze(1)\n    return -w[y]*(-torch.expm1(lp)).pow(gamma)*lp\ndef loss_A0(z,y,ctx):\n    if CFG['a0_ce_backend']=='native':return F.cross_entropy(z,y,reduction='none'),{}\n    require(CFG['a0_ce_backend']=='logsoftmax_gather','CE backend không hợp lệ')\n    return -F.log_softmax(z,1).gather(1,y[:,None]).squeeze(1),{}\ndef loss_A3(z,y,ctx):return focal_vector(F.log_softmax(z,1),y,ctx.w,ctx.hp['gamma']),{}\ndef loss_A4(z,y,ctx):\n    c=focal_vector(F.log_softmax(z,1),y,ctx.w,ctx.hp['gamma']);return c,{'C':c}\ndef loss_A6(z,y,ctx):\n    lp,o,_,_=ordinal_parts(z,y);c=-lp.gather(1,y[:,None]).squeeze(1)\n    return c+ctx.hp['lambda']*o,{'C':c,'O':o}\ndef loss_A8(z,y,ctx):\n    lp,o,_,_=ordinal_parts(z,y);c=focal_vector(lp,y,ctx.w,ctx.hp['gamma'])\n    return c+ctx.hp['lambda']*o,{'C':c,'O':o}\ndef loss_A9(z,y,ctx):\n    lp,_,emd,_=ordinal_parts(z,y);c=focal_vector(lp,y,ctx.w,ctx.hp['gamma'])\n    return c+ctx.hp['lambda']*emd,{'C':c,'O':emd}\ndef loss_A11(z,y,ctx):\n    o=ordinal_parts(z,y)[1];return o,{'O':o}\ndef loss_A12(z,y,ctx):\n    lp,o,_,d=ordinal_parts(z,y);c=focal_vector(lp,y,ctx.w,ctx.hp['gamma'])\n    lam=(ctx.hp['alpha']*ctx.w[y]*d).detach()\n    return c+lam*o,{'C':c,'O':o,'lambda':lam,'D':d.detach()}\n\ndef slace_tables(counts,alpha):\n    n=torch.as_tensor(counts,dtype=torch.float64);k=len(n)\n    require(bool((n>0).all()),'SLACE yêu cầu đủ K lớp ở train')\n    prox=torch.empty(k,k,dtype=torch.float64)\n    for predicted in range(k):\n        for target in range(k):\n            lo,hi=sorted([predicted,target]);mass=n[lo:hi+1].sum()-n[predicted]/2\n            prox[predicted,target]=-torch.log(mass/n.sum())\n    soft=F.softmax(alpha*prox.T,dim=1) # max(prox)-prox: hằng số triệt tiêu trong softmax\n    dominance=[]\n    for target in range(k):\n        order=prox[:,target].argsort().flip(0)\n        rank=torch.empty(k,dtype=torch.long);rank[order]=torch.arange(k)\n        dominance.append(rank[None,:]<=rank[:,None])\n    return soft,torch.stack(dominance)\ndef loss_SLACE(z,y,ctx):\n    lp=F.log_softmax(z,1)\n    logmass=torch.logsumexp(lp[:,None,:].masked_fill(~ctx.dom[y],-torch.inf),dim=2)\n    v=-(ctx.soft[y]*logmass).sum(1)\n    return v,{}\ndef corn_sums(z,y):\n    j=torch.arange(z.shape[1],device=z.device)\n    eligible=y[:,None]>=j;target=(y[:,None]>j).to(z.dtype)\n    values=F.binary_cross_entropy_with_logits(z,target,reduction='none')\n    return (values*eligible).sum(),eligible.sum()\ndef loss_CORN(z,y,ctx):\n    num,den=corn_sums(z,y);return num/den,{}\ndef corn_decode(z):\n    require(z.ndim==2 and z.shape[1]==K-1,'CORN cần conditional logits (N,K-1)')\n    return (torch.sigmoid(z).cumprod(dim=1)>.5).sum(dim=1)\n\ndef decoded_predictions(p,method=None):\n    p=np.asarray(p)\n    # Sum the tail directly: avoids cancellation from 1-CDF near 0.5.\n    return (np.cumsum(p[:,::-1],axis=1)[:,::-1][:,1:]>.5).sum(1) if method=='CORN' else p.argmax(1)\n\ndef probabilities(z,method):\n    if method!='CORN':return F.softmax(z,1)\n    survival=z.sigmoid().cumprod(1)\n    return torch.cat([1-survival[:,:1],survival[:,:-1]-survival[:,1:],survival[:,-1:]],1)\nLOSS_FUNCTIONS={m:globals()['loss_'+m] for m in METHODS}\nclass LossContext(nn.Module):\n    def __init__(self,method,counts,hp):\n        super().__init__();self.method=method;self.hp=hp\n        self.register_buffer('w',class_weights(counts,hp.get('beta',CFG['sqrt_beta']),method!='A3'))\n        soft,dom=slace_tables(counts,hp.get('alpha',1.0))\n        self.register_buffer('soft',soft.float());self.register_buffer('dom',dom)\n    def forward(self,z,y):\n        # FP16 model -> FP32 loss; preserve float64 for numerical tests.\n        z=z.float() if z.dtype in (torch.float16,torch.bfloat16) else z\n        value,parts=LOSS_FUNCTIONS[self.method](z,y,self)\n        return value.mean(),{k:v.mean() for k,v in parts.items()}\n    def numerator_denominator(self,z,y):\n        z=z.float() if z.dtype in (torch.float16,torch.bfloat16) else z\n        if self.method=='CORN':\n            n,d=corn_sums(z,y);return n,d,{}\n        v,c=LOSS_FUNCTIONS[self.method](z,y,self)\n        return v.sum(),len(y),{k:x.sum() for k,x in c.items()}\n\n"
def fixture_values():
    result={}
    prior=torch.tensor([.4,.1,.2,.1,.2],dtype=torch.float64)
    y=torch.tensor([0,1,2,3,4])
    for m,hps in grids().items():
        if m=='CORAL':continue
        for i,hp in enumerate(hps):
            z=torch.linspace(-1.7,2.3,25,dtype=torch.float64).reshape(5,5).requires_grad_()
            loss=per_image(m,z,y,hp,prior)
            grad,=torch.autograd.grad(loss.mean(),z)
            p,pred=decode(m,z.detach().numpy())
            result[f'GD2/{m}/{i}']=np.concatenate([loss.detach().numpy().ravel(),grad.numpy().ravel(),p.ravel(),pred.ravel()]).tolist()
    methods=('A0','A3','A4','A6','A8','A9','A11','A12','SLACE','CORN')
    ns=dict(torch=torch,nn=nn,F=F,np=np,math=math,K=5,require=require,METHODS=methods,
            CFG=dict(a0_ce_backend='native',sqrt_beta=.999))
    exec(MVP_FIXTURE_SOURCE,ns)
    for m in methods:
        z=torch.linspace(-1.7,2.3,20 if m=='CORN' else 25,dtype=torch.float64).reshape(5,-1).requires_grad_()
        hp={'beta':.999,'gamma':2.,'lambda':.5,'alpha':1.}
        ctx=ns['LossContext'](m,[40,10,20,10,20],hp)
        loss,_=ctx(z,y); grad,=torch.autograd.grad(loss,z)
        prob=ns['probabilities'](z,m).detach().numpy()
        pred=ns['decoded_predictions'](prob,m)
        result[f'MVP/{m}']=np.concatenate([[loss.item()],grad.numpy().ravel(),prob.ravel(),pred.ravel()]).tolist()
    return result

def regression_fixture():
    # Reference values generated from unmodified GD2 loss/decoder + MVP code, CPU float64.
    expected=REGRESSION_EXPECTED
    actual=fixture_values()
    assert set(expected)==set(actual)
    assert len({k.split('/')[1] for k in actual if k.startswith('GD2/')})==8
    assert len({k.split('/')[1] for k in actual if k.startswith('MVP/')})==10
    for key in expected:np.testing.assert_allclose(actual[key],expected[key],rtol=1e-8,atol=1e-10,err_msg=key)

REGRESSION_EXPECTED = {'GD2/CE_OVERSAMPLING/0': [1.9703836644340114, 1.8037169977673444, 1.6370503311006779, 1.4703836644340114, 1.3037169977673448, -0.17211932763163149, 0.03293712262006764, 0.03891061277704951, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, -0.16706287737993236, 0.03891061277704952, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, 0.03293712262006764, -0.1610893872229505, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, 0.03293712262006764, 0.03891061277704952, -0.1540325424248495, 0.05430413465936386, 0.027880672368368515, 0.032937122620067635, 0.03891061277704951, 0.0459674575751505, -0.14569586534063617, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/FOCAL/0': [1.827892373794332, 1.6485168050338597, 1.4691985765622741, 1.2903927468320149, 1.1127354998075103, -0.18515369094765366, 0.03543140625876016, 0.04185726072625932, 0.049448510812998704, 0.058416513149635516, 0.0300124629771936, -0.17983671110877356, 0.04188576623840765, 0.04948218609659919, 0.05845629579657315, 0.029969129963793317, 0.035404343747251085, -0.17315611035799894, 0.04941074203568261, 0.05837189461127194, 0.029836030789341154, 0.035247105651568196, 0.04163953528485565, -0.16483532454412017, 0.05811265281835518, 0.029578070317102908, 0.0349423613615818, 0.04127952244461887, 0.048765993678071655, -0.15456594780137523, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/FOCAL/1': [1.6957055574936613, 1.5066707581305279, 1.318557173450682, 1.1324346708636877, 0.9497308807450476, -0.19540272580352697, 0.03739268348677559, 0.04417423600209162, 0.052185693681455446, 0.06165011263320434, 0.03157097563130405, -0.18917542450092703, 0.04406084586313809, 0.0520517390600864, 0.061491863946398544, 0.03133620551592834, 0.037019352685939845, -0.18105482097986883, 0.05166466857714174, 0.06103459420085894, 0.03089489941402434, 0.036498011127194405, 0.043117305493997324, -0.1706852633188714, 0.06017504728365537, 0.030179864386590698, 0.03565329705197199, 0.04211939372533915, 0.049758184361017366, -0.1577107395249192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/FOCAL/2': [1.459318502085149, 1.2585437605874505, 1.0620278354479797, 0.8721589574159074, 0.6918593125543713, -0.2088497099511899, 0.03996592713021801, 0.047214164175112656, 0.05577694448301749, 0.06589267416284175, 0.03328963767753243, -0.19947376389866506, 0.0464594319693783, 0.05488533373284814, 0.06483936051890624, 0.03239186114799448, 0.03826646245928145, -0.18715420469060473, 0.05340515047226358, 0.06309073061106525, 0.03105076141559174, 0.03668214032571614, 0.043334828439983576, -0.17154635519110656, 0.06047862500981512, 0.02917503999417855, 0.0344662372928945, 0.040717048318259175, 0.04810150901192912, -0.15245983461726134, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/FOCAL/3': [1.2558845968964771, 1.051279709761501, 0.8554070661301577, 0.6717043080468914, 0.5040052061829339, -0.2147502652428515, 0.041095070009418005, 0.04854808887306866, 0.05735279031492648, 0.06775431604543837, 0.03358597438153906, -0.201249433501985, 0.04687300315549902, 0.05537391036003304, 0.0654165456049139, 0.031850651290557086, 0.037627098558652254, -0.18402719386598337, 0.05251284626839397, 0.06203659774838009, 0.0295029490291288, 0.03485361604580572, 0.04117468224173374, -0.1629951454522034, 0.05746389813553517, 0.026490912284292255, 0.03129531507335911, 0.036971046335823994, 0.04367613056336397, -0.1384334042568393, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/FOCAL/4': [0.9301415058479121, 0.7335305488556374, 0.5549408577183497, 0.39842181545416755, 0.26746655606294106, -0.2109156942899965, 0.040361278311487135, 0.04768121640984367, 0.05632870150386914, 0.06654449806479658, 0.03149874082371571, -0.18874258864090004, 0.043960034068144103, 0.051932643996330574, 0.061351169752709704, 0.028137425005120766, 0.03324044002102563, -0.1625728566449154, 0.04639077110867228, 0.054804220510096764, 0.02412970453497095, 0.02850587771175934, 0.03367571546266163, -0.13330954463274622, 0.04699824692335432, 0.019617147766211138, 0.02317492178433757, 0.02737793516727409, 0.03234320879261981, -0.10251321351044261, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/LOGIT_ADJUSTMENT/0': [1.5642614090883167, 2.0907419229815956, 1.5775016660349563, 1.757408589648262, 1.2441683327016229, -0.15815149985518356, 0.024719080704444202, 0.041298067227780344, 0.034498256167828124, 0.0576360957551309, 0.041848500144816426, -0.1752809192955558, 0.04129806722778036, 0.034498256167828124, 0.0576360957551309, 0.041848500144816426, 0.024719080704444188, -0.15870193277221967, 0.034498256167828124, 0.0576360957551309, 0.041848500144816426, 0.024719080704444188, 0.04129806722778036, -0.1655017438321719, 0.0576360957551309, 0.04184850014481644, 0.024719080704444188, 0.04129806722778037, 0.03449825616782813, -0.1423639042448691, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/LOGIT_ADJUSTMENT/1': [1.21763711711741, 2.4372648115706337, 1.5774509643440222, 2.1039314782373006, 1.2441176310106892, -0.14081428279035843, 0.01747991582963289, 0.04130016116270369, 0.024395187721294675, 0.057639018076727215, 0.05918571720964155, -0.1825200841703671, 0.041300161162703686, 0.024395187721294675, 0.05763901807672722, 0.05918571720964155, 0.017479915829632882, -0.15869983883729633, 0.024395187721294675, 0.057639018076727215, 0.05918571720964155, 0.017479915829632882, 0.041300161162703686, -0.17560481227870534, 0.057639018076727215, 0.05918571720964155, 0.017479915829632882, 0.041300161162703686, 0.024395187721294675, -0.14236098192327282, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/LOGIT_ADJUSTMENT/2': [0.9305137788801806, 2.84328865389335, 1.6369012163867653, 2.509955320560017, 1.3035678830534319, -0.12112979018517589, 0.011646767953705091, 0.038916415354556026, 0.01625437406828531, 0.05431223280862947, 0.07887020981482411, -0.18835323204629492, 0.03891641535455604, 0.01625437406828532, 0.05431223280862947, 0.07887020981482412, 0.011646767953705091, -0.16108358464544398, 0.01625437406828532, 0.05431223280862947, 0.07887020981482412, 0.011646767953705091, 0.03891641535455603, -0.1837456259317147, 0.05431223280862947, 0.07887020981482412, 0.011646767953705091, 0.038916415354556026, 0.01625437406828532, -0.14568776719137053, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/LOGIT_ADJUSTMENT/3': [0.6994854123427513, 3.305407467915866, 1.752446440129309, 2.972074134582533, 1.4191131067959755, -0.1006318187562403, 0.007336852226239772, 0.034669867100499394, 0.010239402127960762, 0.04838569730154038, 0.0993681812437597, -0.19266314777376023, 0.034669867100499394, 0.010239402127960765, 0.04838569730154038, 0.09936818124375968, 0.007336852226239767, -0.16533013289950063, 0.010239402127960762, 0.04838569730154038, 0.09936818124375968, 0.00733685222623977, 0.03466986710049937, -0.18976059787203925, 0.04838569730154038, 0.09936818124375968, 0.007336852226239767, 0.03466986710049937, 0.010239402127960762, -0.15161430269845963, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/0': [1.7673457442600915, 1.8290892200771676, 1.660597250131489, 1.4912289727103158, 1.1994287300999846, -0.13431328234448253, 0.00824906554474636, 0.03520470358380542, 0.04165268142252933, 0.04920683179340144, 0.00667785210722655, -0.12617484584171015, 0.017863492251742382, 0.04656280668784874, 0.055070694794892516, 0.028228168836751496, 0.011814495278456093, -0.12010661894420294, 0.02503225528474393, 0.05503169954425144, 0.02827423628214864, 0.033348534228556985, 0.017863492251742382, -0.11296057338241841, 0.03347431061997043, 0.025263629816088533, 0.02984544971966844, 0.03520470358380542, 0.02005629724760724, -0.11037008036716965, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/1': [1.6133748883176116, 1.8011764410854383, 1.639727224832526, 1.4698701602234332, 1.114841436818789, -0.10974857720513455, -0.005713465047858243, 0.03190903015836997, 0.038302898586133546, 0.04525011350848928, -0.005304380815008323, -0.1000743610584608, 0.005715270933327726, 0.04541048641563629, 0.054252984524505145, 0.0274121696582384, -0.0001680650819790845, -0.09400652098348108, 0.012883576989508483, 0.053878839417713306, 0.02785416987606967, 0.03239230607658639, 0.005715270933327726, -0.08705618071941092, 0.021094433833427153, 0.023232182898973365, 0.027445085643219742, 0.03190903015836997, 0.0051443478950555545, -0.08773064659561865, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/2': [1.50932049825617, 1.7832505673213077, 1.6370648420308789, 1.4595734427340343, 1.0609198380752956, -0.09209657357978455, -0.015228744948945444, 0.0286216501599654, 0.03607374906158821, 0.04262991930717641, -0.013470768256815079, -0.08136102603384056, -0.0025461940677302753, 0.04360431370518732, 0.05377367465319863, 0.025956891083130765, -0.008147689065476008, -0.07507255100264372, 0.004882761391419732, 0.05238058759356927, 0.027602628987052298, 0.030698454230788725, -0.0025461940677302753, -0.06845516655944198, 0.012700277409331254, 0.021886925852544217, 0.025844652294921923, 0.0286216501599654, -0.004999648182279168, -0.07135358012515237, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/3': [1.4309146395218846, 1.7558831298366022, 1.6356118798714383, 1.4450468967861136, 1.0225071074091803, -0.0788434061246714, -0.020981095887281385, 0.02477528850801231, 0.03435720621707787, 0.04069200728686263, -0.018404685049851478, -0.06753453669833599, -0.007621245232742106, 0.0405580871930822, 0.053002379787847415, 0.023474098922183006, -0.012754090075917535, -0.06085914748699286, 0.00026479532200909963, 0.049874343318718324, 0.02716943737681214, 0.02781895827863004, -0.0076212452327421125, -0.054795407783883844, 0.007428257361183781, 0.020891792295808086, 0.02459302653938223, 0.02477528850801231, -0.011216916209585752, -0.05904319113361687, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/4': [1.3686658623606396, 1.7194916575628427, 1.6313652272350285, 1.4259846229777904, 0.9940385441957091, -0.06853418151456603, -0.024051978729108442, 0.02057398970964351, 0.03282898038539279, 0.03918319014863818, -0.02103517812168113, -0.057010665782824384, -0.010438553426594381, 0.03665635144553715, 0.05182804588556277, 0.0202785933420454, -0.014997807413111927, -0.04987835502992612, -0.0020127238508644064, 0.0466102929518571, 0.026442640102038874, 0.024137918520767188, -0.010438553426594381, -0.04449223285805442, 0.004350227661842766, 0.020115104823053058, 0.023425839494611553, 0.02057398970964351, -0.014648837838327213, -0.049466096188980915, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/NULS/5': [1.3175929849874606, 1.6776377011368147, 1.6220969608164144, 1.404294679102596, 0.9725410595012803, -0.06028677193502661, -0.025355627270408965, 0.01641859940059156, 0.031266471782377916, 0.03795732802246608, -0.02214988554219128, -0.04878452700546949, -0.01176733045154559, 0.03247127534066494, 0.050230467658541424, 0.01682780759364602, -0.01575788107916833, -0.04123326597399365, -0.0028465696017450364, 0.04300990906126102, 0.0253578896792498, 0.02020573577217945, -0.011767330451545585, -0.036518987436983986, 0.0027226924371003573, 0.019474918100106972, 0.02215214795103211, 0.016418599400591562, -0.016241303439063152, -0.04180436201266749, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/0': [1.7879892255394216, 1.7201985821908714, 1.6370503311006779, 1.5539020800104841, 1.4861114366619346, -0.05785043338706488, -0.019061421511668914, 0.007371901500730851, 0.02683826221823867, 0.04270169117976429, -0.015380049407631158, -0.03838774955786323, -0.004350108998950154, 0.019728503456708724, 0.03838940450773585, 0.002929714629347537, -0.008200052128596223, -0.028913122247580796, 0.004830282826486631, 0.029353176920342883, 0.011965942216740504, 0.006698168501625871, -0.004350108998950159, -0.025357414602780393, 0.011043412883364174, 0.01627822888876894, 0.013807927263155806, 0.007371901500730851, -0.006031086556586063, -0.03142697109606955, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/1': [1.8790405923777105, 1.767272633573654, 1.6370503311006774, 1.5068280286277016, 1.3950600698236455, -0.09940105694339764, -0.013887208830479685, 0.021684903889795763, 0.039630473415925634, 0.05197288846815593, -0.010422522505940248, -0.0711817559786915, 0.0006074179027407583, 0.031876499649708935, 0.04912036093218211, 0.014390511195099544, -0.003732937360213142, -0.06076894491585098, 0.009297397594869706, 0.04081397348609488, 0.022696898641186767, 0.018846164694626084, 0.0006074179027407583, -0.05815142102360865, 0.016000939785055096, 0.025549426177160595, 0.02660013846084278, 0.021684903889795767, -0.0008568738753968286, -0.0729775946524023, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/2': [1.9443352256349085, 1.798029976212193, 1.637050331100678, 1.4760706859891624, 1.3297654365664477, -0.14506012248424832, 0.009532131165523813, 0.03574309162939832, 0.04553878020347516, 0.05424611948585105, 0.006922258832387608, -0.12192577074188271, 0.01795219924106861, 0.04313104474306846, 0.05392026792535807, 0.025078620345068244, 0.012232603027779787, -0.11407624399177423, 0.02526293798286264, 0.051502082636063595, 0.027496805634362728, 0.030100709787985607, 0.01795219924106861, -0.10889543578679987, 0.033345721123382945, 0.02782265719485571, 0.032508445248392304, 0.03574309162939832, 0.022562466120606663, -0.118636660193253, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/3': [1.8837028666688227, 1.7822437453346451, 1.6370503311006779, 1.4918569168667108, 1.3903977955325333, -0.08618926057601915, -0.03624978906206766, 0.02347292609323939, 0.04470025508495377, 0.05426586845989368, -0.023531001324480435, -0.051826397359626616, -0.012501060915799429, 0.034495962590566295, 0.053362497009340204, 0.016982935458439926, -0.015903145780579022, -0.041613376601799965, -0.002872810825496171, 0.04340639774943527, 0.02693903471834486, 0.02146562763548344, -0.012501060915799429, -0.038796062404543766, 0.0028924609665149097, 0.02784240616889833, 0.0316699201298709, 0.02347292609323939, -0.0232194541069848, -0.05976579828502382, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/4': [1.9217078167848127, 1.8002014777933162, 1.6370503311006779, 1.4738991844080394, 1.352392845416543, -0.11638630901227538, -0.02013573386973451, 0.03626827084251389, 0.04594965361524212, 0.05430411842425389, -0.014062079320346643, -0.08107509713093669, -0.0030321389116656386, 0.043879250929288086, 0.05429006443366089, 0.025813899566211853, -0.008575118809490027, -0.07393135875952182, 0.004455216145592825, 0.0522373618572072, 0.027866602142665557, 0.030848915974205245, -0.0030321389116656334, -0.06804476217585384, 0.012361382970648704, 0.027880656133258554, 0.032919318660159264, 0.03626827084251389, -0.007105398914651661, -0.08996284672128006, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/SORD/5': [1.9504239104217174, 1.8036290135351245, 1.6370503311006777, 1.4704716486662315, 1.3236767517796393, -0.14822670562492343, 0.009103580739288266, 0.03885153533323486, 0.045967454893038696, 0.05430413465936163, 0.006584899017764882, -0.12441854133765493, 0.01761483942644589, 0.04591467063060389, 0.05430413226284028, 0.02782789935182104, 0.011646968225349335, -0.11840353240041893, 0.024677303180432184, 0.05425136164281638, 0.02788066997184495, 0.03288433567552105, 0.0176148394264459, -0.11138820638257209, 0.03300836130876024, 0.027880672368366284, 0.03293711993795583, 0.03885153533323486, 0.022133915694371117, -0.12180324333392811, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CE_CS/0': [2.0163571908857127, 1.8268231954979786, 1.649789200110245, 1.4852552047225114, 1.3332212093347777, -0.1734011004602499, 0.03162874395842645, 0.03809452001071815, 0.04643984093700406, 0.05723799555410122, 0.027410710242064266, -0.16782392904786977, 0.03825472779425943, 0.046054510850623294, 0.05610398016092283, 0.028222520944378424, 0.032723397945833975, -0.1615850644221993, 0.04566918076424251, 0.05496996476774443, 0.029034331646692585, 0.033270724939537734, 0.03857514336134197, -0.15471614932213829, 0.053835949374566025, 0.029846142349006743, 0.033818051933241486, 0.03873535114488322, 0.04489852059148095, -0.1472980660186124, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CE_CS/1': [2.108304243789115, 1.873035590959247, 1.6752669381293792, 1.5149982852995114, 1.3922296324696437, -0.17596464611748672, 0.029011986635144083, 0.03646233447805544, 0.047384607660711224, 0.06310571734357596, 0.026470785989455767, -0.16934603238374465, 0.036942957828679256, 0.04622861740156888, 0.05970367116404077, 0.02890621809639824, 0.03229594859736663, -0.16257641882069696, 0.04507262714242654, 0.056301624984505555, 0.03134165020334072, 0.03393792957847792, 0.037904204529926856, -0.1560833631167158, 0.05289957880497036, 0.033777082310283195, 0.03557991055958918, 0.03838482788055064, 0.042760646624141856, -0.15050246737456488, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CE_CS/2': [2.4301189289510243, 2.0347789750736864, 1.764439021196349, 1.6190990673190115, 1.598759113441674, -0.18493705591781556, 0.01985333600365578, 0.030749685113735964, 0.05069129119368626, 0.08364274360673758, 0.023181051105326023, -0.17467339405930665, 0.032351762949148634, 0.046837990329878454, 0.07230258967495355, 0.031299158128467605, 0.030799875877730958, -0.16604615921543872, 0.04298468946607065, 0.06096243574316953, 0.03941726515160919, 0.036273145814768544, 0.03555591861997396, -0.16086861139773717, 0.049622281811385505, 0.047535372174750776, 0.04174641575180612, 0.037157996455386616, 0.03527808773845503, -0.16171787212039854, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CE_CS/3': [3.3495894579850507, 2.496902929686371, 2.019216401387691, 1.916529873089012, 2.1888433447903326, -0.21057251249018372, -0.006314237229167951, 0.01442782978710887, 0.06013895843075779, 0.14231996150148502, 0.013781808579241037, -0.1898944274180552, 0.01923406329334686, 0.04857905583933437, 0.10829949970613295, 0.038136129648665786, 0.026525382393057576, -0.17595970320041515, 0.03701915324791094, 0.07427903791078086, 0.062490450718090534, 0.04294519220417034, 0.028846530305822838, -0.1745407493435125, 0.04025857611542879, 0.08684477178751529, 0.05936500201528309, 0.03365276381206083, 0.013899348065064102, -0.19376188567992328, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CE_CS/4': [6.5677363096041415, 4.114336770830765, 2.910937232057389, 2.9575376932840136, 4.2541381545106365, -0.3002966104934723, -0.09790074354405102, -0.04269866385608597, 0.09320579376050812, 0.347690224133101, -0.01911554026205642, -0.24316804417367516, -0.026677885501959347, 0.054672785122430054, 0.23428868481526077, 0.06206552996935943, 0.011564655196700756, -0.2106571071478327, 0.016139776484351994, 0.12088714549742055, 0.14324660020077526, 0.06629735456707662, 0.005363671206293924, -0.2223932321537261, 0.007485606179580294, 0.22442767043219108, 0.12103005393745249, 0.021384449560420554, -0.06092624079180416, -0.30591593313825993, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/0': [2.663307567325099, 1.8391823594229675, 1.374951378994393, 1.3434363095410196, 1.8342281841098176, -0.08549380834220427, -0.06156819103191008, -0.02269753401833155, 0.03810069307353098, 0.13165884031891498, -0.026669765051218024, -0.06977903236041512, -0.03412484289267652, 0.021986284360975786, 0.10858735594333388, 0.021160703378268877, -0.012115628448784867, -0.06089492143984404, -0.012253465066767513, 0.06410331157712756, 0.05552220199923681, 0.029636067728978484, -0.009843774432912553, -0.06869979151223389, -0.006614703783068818, 0.07324301412520741, 0.05172911563864399, 0.01798342373963832, -0.03321120280739933, -0.10974435069609036, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/1': [4.683261323140913, 2.7512613517595335, 1.7617650427899785, 1.8222163481968534, 3.009173732795662, -0.15091260164927117, -0.138851363702319, -0.07397604418649634, 0.061321538741635095, 0.30241847079645146, -0.05638444175100167, -0.10488277509464074, -0.07559501490231069, 0.022440056277290066, 0.21442217547066306, 0.035648996626913856, -0.02670564959843829, -0.07813099484891713, -0.03261547986549267, 0.10180312768593425, 0.1121987203611222, 0.04520493032274147, -0.030041126839149404, -0.0925601440896588, -0.034802379755055395, 0.1671148905996549, 0.09613199178016331, 0.008158827522605702, -0.09209654593608924, -0.1793091639663347, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/2': [8.464496690106401, 4.262265493314931, 2.3088021722409215, 2.604106726884369, 5.148179157245276, -0.27358590171703406, -0.28377274411796266, -0.18858250942071947, 0.08610156467690078, 0.6598395905788157, -0.10566098358687477, -0.16309613090245906, -0.14436596895372975, 0.011122551096371752, 0.4020005323466918, 0.056138537434786105, -0.04733905538358845, -0.10250648362608651, -0.06141171735109142, 0.15511871892598034, 0.21181266134794854, 0.0634984824386491, -0.06300405343778993, -0.13150124066548874, -0.08080584968331886, 0.3613613881526126, 0.16941648256425365, -0.02585867838884004, -0.19914601884682037, -0.3057731734812058, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/3': [29.23690052721469, 11.009207950968655, 4.176503758733979, 6.026223751440861, 16.458868545416035, -0.9490942761143234, -1.0817915961901456, -0.9380930156353274, 0.04671345967492346, 2.9222654282648737, -0.32599395269884773, -0.423388778260493, -0.4518653983025087, -0.11340356384774142, 1.314651693109591, 0.12609420554782055, -0.1177859092531956, -0.18572960799857147, -0.15972822191973923, 0.3371495336236858, 0.6916776142555829, 0.09921148132752569, -0.20714212077959948, -0.30178024741006515, -0.28196672739344375, 1.5737535484637692, 0.47436663001402, -0.3108412289924838, -0.7640961068234937, -0.9731828426618118, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/4': [394.96283179247854, 85.70483411454725, 15.382713277692325, 42.77289731643608, 204.64422642342947, -12.884001181781768, -15.181218145782488, -16.435173139366857, -6.738578374690052, 51.238970841621175, -2.7703013441025544, -3.310996767339726, -3.8631711644752897, -2.710935924980711, 12.655405200898281, 0.5458282142260272, -0.5404670324708386, -0.6850683542334811, -0.749627249331626, 1.4293344218099189, 6.5819799474851886, -0.26272347488757863, -1.7526856928074435, -2.127624239762724, -2.4389465400274406, 26.99026529935339, 2.2759517382678798, -7.084807140136906, -10.13628917836717, -12.045120719117193, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/CDW_CE/5': [5789.40259117551, 726.6270529454245, 60.20755135352571, 351.8993057529797, 2881.2188253212075, -189.32262102981616, -223.61881893490119, -258.03740628006983, -181.60829648760506, 852.5871427323924, -23.77062667703607, -28.11994977296695, -33.17148612996748, -31.60482208419549, 116.66688466416599, 2.224764248938854, -2.2311915253414107, -2.68242333917312, -3.1092233589791736, 5.798073974554851, 60.2543154382416, -7.472592795231632, -14.742011660688686, -17.47269972802536, -20.5670112542959, 443.9051275613075, -16.40833001753579, -115.07538432558405, -143.1908736518316, -169.23053956635607, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/0': [2.2899287833369253, 1.9403234869017216, 1.6907181904665183, 1.541112894031315, 1.4915075975961116, -0.18481050185124487, 0.022603863975555444, 0.03415349844866981, 0.051447321515770035, 0.07660581791124957, 0.021683983767268405, -0.1730175200748145, 0.03543516071699995, 0.0483646808247238, 0.06753369476582236, 0.02817846938578167, 0.031361095874815594, -0.16328317701466993, 0.04528204013367755, 0.058461571620395135, 0.03467295500429494, 0.035739711824445665, 0.037998485253660216, -0.15780060055736872, 0.04938944847496791, 0.041167440622808214, 0.04011832777407572, 0.039280147521990334, 0.03911675875158505, -0.15968267467045932, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/1': [2.338171876047622, 1.9885665796124181, 1.7389612831772148, 1.5893559867420115, 1.5397506903068081, -0.18237351026057877, 0.02247009332693815, 0.03238187064639867, 0.04974652446997912, 0.07777502181726284, 0.024120975357934515, -0.17315129072343177, 0.03366353291472881, 0.046663883778932866, 0.06870289867183561, 0.030615460976447784, 0.03122732522619829, -0.16505480481694107, 0.04358124308788662, 0.0596307755264084, 0.03710994659496106, 0.03560594117582837, 0.03622685745138908, -0.15950139760315962, 0.05055865238098119, 0.04360443221347432, 0.03998455712545842, 0.037508519719719184, 0.037415961705794115, -0.15851347076444608, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/2': [2.5612308095291425, 2.028686883325402, 1.696142957121662, 1.5635990309179217, 1.631055104714182, -0.19993866766152435, 0.012404375979660551, 0.031168011922561262, 0.05862798250218052, 0.097738297257122, 0.013050303575502178, -0.17883839212107933, 0.03373133645922152, 0.05246270112008804, 0.0795940509662676, 0.02603927481252872, 0.029918839778180842, -0.1637053390041182, 0.04629741973799554, 0.06144980467541315, 0.03902824604955526, 0.03867607167744099, 0.038857985532542064, -0.15986786164409697, 0.04330555838455871, 0.0520172172865818, 0.047433303576701114, 0.041421310069202306, 0.03396685697381054, -0.17483868790629578, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/3': [2.609473902239839, 2.076929976036099, 1.7443860498323585, 1.6118421236286182, 1.6792981974248784, -0.19750167607085825, 0.012270605331043257, 0.02939638412029012, 0.0569271854563896, 0.09890750116313529, 0.015487295166168289, -0.1789721627696966, 0.031959708656950386, 0.0507619040742971, 0.08076325487228085, 0.02847626640319483, 0.029785069129563538, -0.16547696680638935, 0.0445966226922046, 0.06261900858142641, 0.041465237640221364, 0.03854230102882368, 0.037086357730270914, -0.1615686586898879, 0.04447476229057197, 0.05445420887724792, 0.047299532928083816, 0.03964968226693117, 0.032266059928019626, -0.1736694840002825, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/4': [2.8807759284320564, 2.1652933724597796, 1.7498108164875021, 1.6343282605152252, 1.8188457045429487, -0.21262984188113773, 0.0020711173351483612, 0.02641089759418157, 0.06410784644280007, 0.12003998050900773, 0.006853614974402072, -0.18479303481596143, 0.030255884399171956, 0.05485992436966132, 0.09282361107272608, 0.026337071829941872, 0.028342813032928783, -0.16589912879583765, 0.04561200229652258, 0.06560724163644441, 0.04582052868548168, 0.041478660881819, 0.03794585800915275, -0.16363591977661615, 0.038390872200162754, 0.06530398554102149, 0.054614508730709194, 0.04179084481414312, 0.02711615815024511, -0.18882549723611897, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'GD2/MEAN_VARIANCE/5': [3.248564140045667, 2.350142954304853, 1.851721768564039, 1.7533005828232253, 2.054879397082412, -0.22288402451008502, -0.008395911957981141, 0.019882155463530716, 0.06788691333762868, 0.1435108676669067, 0.0030939179639680636, -0.19088144815946084, 0.025008804536851247, 0.0555563505734437, 0.10722237508519784, 0.02907186043802114, 0.02663301563905943, -0.16986454638982826, 0.04322578780925871, 0.07093388250348896, 0.05504980291207422, 0.04414747943757972, 0.0352621026834923, -0.1691047749549263, 0.03464538992178008, 0.0810277453861273, 0.061661943236099984, 0.04038875175681281, 0.01856466228088873, -0.20164310265992885, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A0': [1.6370503311006779, -0.17211932763163149, 0.03293712262006764, 0.03891061277704951, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, -0.16706287737993236, 0.03891061277704952, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, 0.03293712262006764, -0.1610893872229505, 0.0459674575751505, 0.05430413465936386, 0.027880672368368515, 0.03293712262006764, 0.03891061277704952, -0.1540325424248495, 0.05430413465936386, 0.027880672368368515, 0.032937122620067635, 0.03891061277704951, 0.0459674575751505, -0.14569586534063617, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A3': [1.037925182916468, -0.08131695970801485, 0.015560987309491254, 0.01838313439253766, 0.02171710723573295, 0.025655730770252988, 0.05107704804997327, -0.3060571317133169, 0.07128376289526192, 0.08421181556456343, 0.0994845052035183, 0.024974094949665, 0.0295034071206821, -0.1442957185083386, 0.04117532155999734, 0.0486428948779942, 0.04764188929225963, 0.05628224200400325, 0.06648961265085349, -0.2632074735018087, 0.09279372955469237, 0.02249392881890644, 0.026573437036473763, 0.03139280654866789, 0.037086218905345664, -0.11754639130939376, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A4': [1.0478444401475646, -0.13414277651099962, 0.025669848583159054, 0.030325342920399387, 0.035825159632735325, 0.042322425374705874, 0.04244506902667625, -0.25433372870273147, 0.05923686571726613, 0.06998008814061633, 0.08267170581817282, 0.02927673366563924, 0.03458637417059714, -0.16915557213885532, 0.04826917353116195, 0.057023290771457, 0.03959044926779567, 0.04677058949253951, 0.055252922912876125, -0.21872562741274507, 0.0771116657395338, 0.026369274420244993, 0.031151616916068138, 0.0368012870213987, 0.043475583629586714, -0.13779776198729854, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A6': [1.939018900941845, -0.20641293291155763, 0.021958025249563744, 0.04193509001576004, 0.06106361565718807, 0.08145620198904578, 0.018587067088442367, -0.18282602821399607, 0.036283398640877734, 0.05438693120116788, 0.07356863128350813, 0.03004780500802238, 0.03071323386642395, -0.17070575144009287, 0.0461302259759325, 0.06381448658971411, 0.037036955088992976, 0.038969939091659335, 0.03904839325370115, -0.1653305119436475, 0.05027522450929411, 0.041821008552552774, 0.044621630466541655, 0.04572507770972134, 0.04255705876189016, -0.17472477549070595, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A8': [1.3498130099887313, -0.16843638179092577, 0.014690751212655156, 0.03334982015910992, 0.0509213177147729, 0.06947449270438781, 0.033151463746750105, -0.2700968795367952, 0.05660965158109434, 0.07839956176663372, 0.10193620244231709, 0.031443866305293104, 0.03236248541695343, -0.1787719363559977, 0.04843194193194395, 0.06653364270180726, 0.048746731988420125, 0.0528034059641312, 0.05539070338952776, -0.2300235969315431, 0.07308275558946405, 0.040309610604429245, 0.042836124762542144, 0.04361575195407052, 0.04006518481632636, -0.16682667213736832, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A9': [1.1513768801832651, -0.14494655106144405, 0.019993091269096968, 0.030388627661947033, 0.04166145942367917, 0.05290337270672089, 0.03763979770368357, -0.26115837242245216, 0.057944082900702056, 0.07421438340123562, 0.09136010841683098, 0.029322079164439695, 0.033492057142123034, -0.17340642704385567, 0.049008919528099826, 0.06158337120919313, 0.04313034403027754, 0.04980459462498744, 0.05587910438034501, -0.22371620810705378, 0.07490216507144382, 0.03180171391608373, 0.03642139947608123, 0.04006872743377166, 0.04160528169291495, -0.14989712251885157, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A11': [0.6039371396823339, -0.0685872105598523, -0.0219581947410078, 0.006048954477421075, 0.030192316164075157, 0.05430413465936386, -0.01858721055985228, -0.03152630166812739, -0.005254428272343578, 0.016838947252034765, 0.03852899324828853, 0.004334265279307724, -0.004447777507287399, -0.019232728434284786, 0.0003255368015639865, 0.019020703860700504, 0.01831256544124892, 0.012065632943183389, 0.0002755609533032683, -0.02259593903759603, -0.008057820300139509, 0.02788067236836852, 0.023369015692948032, 0.013628929865343652, -0.006820797626520696, -0.05805782030013951, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/A12': [1.5445887225190447, -0.17452968783232528, 0.012739979347442029, 0.0338872108848817, 0.05360361111881594, 0.07429888648118563, 0.02221989818230985, -0.2886382218527772, 0.05351940159561028, 0.08830293351405269, 0.1245959885608044, 0.0327931704077327, 0.030977843718630813, -0.18475929469822455, 0.04853328509244278, 0.0724549954794183, 0.06057258567435057, 0.06059512746115471, 0.055568654617921966, -0.24461555947289798, 0.06787919171947081, 0.04792135688403159, 0.04921613654664013, 0.04733660756425254, 0.038203028112512714, -0.182677129107437, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/SLACE': [1.0911337025893268, -0.09379081815628858, -0.006563075343567874, 0.01733644417640805, 0.034037248712681836, 0.048980200610766564, 0.017290632979167372, -0.11390211408453851, 0.00781397705133502, 0.037765640542635974, 0.051031863511400204, 0.025402390735513404, 0.01581676200749169, -0.08650330960277389, 0.0028182297127526588, 0.04246592714701615, 0.026534709399055237, 0.02817968193513901, 0.0251925866202744, -0.09937919534767949, 0.019472217393210877, 0.026099676094442355, 0.02727703329286349, 0.02508062550116488, 0.010887424111139942, -0.08934475899961068, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033822, 0.19455306388524754, 0.22983728787575244, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.1945530638852475, 0.22983728787575242, 0.2715206732968192, 0.13940336184184257, 0.16468561310033816, 0.19455306388524754, 0.22983728787575242, 0.2715206732968192, 0.1394033618418426, 0.16468561310033816, 0.19455306388524754, 0.22983728787575247, 0.2715206732968192, 4.0, 4.0, 4.0, 4.0, 4.0], 'MVP/CORN': [0.5093672039338212, 0.01103323322025248, 0.0, 0.0, 0.0, -0.05015861549676707, 0.024541628743873202, 0.0, 0.0, -0.03599623474386127, -0.032247790018192536, 0.042853680783579214, 0.0, -0.021744617156276902, -0.018697126518669862, -0.01593971501009224, 0.05794360493380676, -0.011331057647895016, -0.00946498769760715, -0.007866010075056233, -0.006508782929632584, 0.8455347349164652, 0.12604354236217702, 0.02223347643688721, 0.004605890222385028, 0.0015823560620854655, 0.702220616954739, 0.19546750811739128, 0.06215510970251605, 0.022340761982011893, 0.017816003243341736, 0.5039472864140578, 0.22395245243943696, 0.10885329289429294, 0.05725718851772216, 0.10598977973449011, 0.3044246401878766, 0.18207364707947216, 0.11459099341413803, 0.07531016758177672, 0.32360055173673646, 0.15863480707053024, 0.11148915680381222, 0.08037697155189139, 0.05918427794034087, 0.5903147866334253, 0.0, 0.0, 0.0, 2.0, 4.0]}

# Training engine, AMP và tài nguyên
def epoch_train(model,dl,method,hp,prior,opt,scaler):
    train_mode(model,True)
    total = torch.zeros((),device=DEVICE)
    seen = overflows = streak = 0
    for x,y,_ in dl:
        x,y = x.to(DEVICE),y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=DEVICE.type=='cuda'):
            z = model(x)
        losses = per_image(method,z,y,hp,prior)
        require(torch.isfinite(losses).all().item(),'Nonfinite training loss')
        scaler.scale(losses.mean()).backward()
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(model.parameters(),5.)
        if torch.isfinite(norm):
            require(norm.item()>0,'Zero gradient')
            streak = 0
        else:
            streak += 1
            overflows += 1
            require(scaler.is_enabled() and streak<=20,'Gradient overflow')
        scaler.step(opt)
        scaler.update()
        total += losses.detach().sum()
        seen += len(y)
    return dict(loss=total.item()/seen,samples=seen,steps=len(dl),amp_overflow_steps=overflows)

@torch.no_grad()
def infer(model,dl,method):
    model.eval()
    ids,ys,logits,probs = [],[],[],[]
    for x,y,ii in dl:
        with torch.autocast('cuda',dtype=torch.float16,enabled=DEVICE.type=='cuda'):
            z = model(x.to(DEVICE))
        if method!='CORAL':
            probs.append(z.float().softmax(1).cpu())
        logits.append(z.float().cpu())
        ids.extend(ii)
        ys.append(y.numpy())
    z = torch.cat(logits)
    p,pred = decode(method,z.numpy(),raw_prob=torch.cat(probs).numpy() if probs else None)
    return dict(ids=np.asarray(ids),y=np.concatenate(ys),logits=z.numpy(),p=p,pred=pred)

def resources():
    process = psutil.Process()
    return dict(host_available_bytes=psutil.virtual_memory().available,
                worker_rss_bytes=process.memory_info().rss,
                child_rss_bytes=sum(p.memory_info().rss for p in process.children() if p.is_running()),
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if DEVICE.type=='cuda' else 0,
                reserved_gpu_bytes=torch.cuda.max_memory_reserved() if DEVICE.type=='cuda' else 0)

# Metrics, checkpoint scoring và calibration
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

def subgroup_masks(s0,ids):
    ac=s0['acquisition'].loc[ids];is_p=ac.size_group.isin(['1050x1050','2048x1536','819x614']).to_numpy()
    masks={'all':np.ones(len(ids),dtype=bool),'P':is_p,'M':~is_p}
    for group in sorted(ac.acquisition_group.unique()):masks['acquisition_'+str(group)]=(ac.acquisition_group==group).to_numpy()
    sm=s0['masks'].set_index('id_code').loc[ids]
    for col in ['unique_pixel_test_keep','phash4_filtered_test_keep']:masks[col]=sm[col].to_numpy(dtype=bool)
    val0=set(next(f for f in s0['folds'] if f['fold']==0)['validation'])
    masks['exclude_fold0_validation']=np.array([i not in val0 for i in ids],dtype=bool)
    if 'crosscheck_test_keep' in sm:
        masks['crosscheck_test_keep']=sm['crosscheck_test_keep'].to_numpy(dtype=bool)
    return masks

def validate_oof(s0,records):
    seen=set()
    for f,arr in records:
        ids=arr['ids'].astype(str).tolist()
        require(ids==list(f['test']),'OOF thứ tự/ID không khớp test fold')
        require(not seen&set(ids),'OOF ID lặp');seen.update(ids)
        require(np.array_equal(arr['y'],s0['images'].loc[ids].grade),'OOF nhãn sai')
        require(len(arr['p'])==len(ids),'OOF probability length sai')
    require(seen==s0['eligible'],'OOF chưa đủ dữ liệu')

def decoded_predictions(p, method=None):
    return np.asarray(p).argmax(1)

def decode(method, logits, temperature=1., raw_prob=None):
    z = np.asarray(logits)
    if method=='CORAL':
        surv = expit(z.astype(np.float64)/temperature)
        pred = (surv>.5).sum(1)  # Preserve raw threshold prediction.
        surv = np.minimum.accumulate(surv,axis=1)  # Only project probabilities.
        p = np.column_stack((1-surv[:,0],surv[:,:-1]-surv[:,1:],surv[:,-1]))
        return p,pred
    if raw_prob is None:
        raw_prob = torch.from_numpy(z).softmax(1).numpy()
    p = raw_prob if temperature==1 else scaled_probs(raw_prob,temperature)
    return p,z.argmax(1)

def calibrate(method, val):
    if method!='CORAL':
        return fit_temperature(val['y'],val['p'])
    def target(logt):
        p,pred = decode(method,val['logits'],np.exp(logt))
        return metrics(val['y'],p,pred)['NLL']
    result = minimize_scalar(target,bounds=(-4,4),method='bounded')
    require(result.success and np.isfinite(result.fun),'CORAL calibration failed')
    return float(np.exp(result.x)) if result.fun<=target(0.) else 1.

def checkpoint_decision(history,vm,best):
    qwk = vm['QWK']
    require(qwk is not None and np.isfinite(qwk) and np.isfinite(vm['NLL']),'Undefined validation metric')
    score = float(np.mean([h['validation']['QWK'] for h in history[-2:]]+[qwk]))
    key = (score,-vm['NLL'])
    return key,key>best

# Checkpoint theo epoch, Resume và artifact theo stage
def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
        'cuda': [torch.cuda.get_rng_state(device=DEVICE)] if DEVICE.type=='cuda' else []}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        require(len(state['cuda']) == 1, 'Checkpoint CUDA RNG không thuộc backend single GPU')
        torch.cuda.set_rng_state(state['cuda'][0].cpu(), device=DEVICE)

def job(stage,method,fold,seed,hp,trial=None):
    suffix = '' if trial is None else f'_t{trial:02d}'
    return dict(run_id=f'{stage}_{method}_f{fold}_s{seed}{suffix}', stage=stage,
                method=method,fold=fold,seed=seed,hp=hp,trial=trial)

def folder(j):
    return OUT/'jobs'/j['run_id']

def identity(j,s0):
    return dict(job=j,protocol_hash=PROTOCOL,split_sha256=s0['summary']['split_sha256'])

def checked_state(path,ident):
    state = torch.load(path,map_location='cpu',weights_only=False)
    require(state['identity']==ident, 'Checkpoint identity mismatch: '+str(path))
    return state

def reconcile_best(directory,last):
    candidate = directory/'candidate.pt'
    if candidate.exists():
        state = checked_state(candidate,last['identity'])
        if state['epoch']==last['best_epoch'] and state['best_key']==last['best_key']:
            os.replace(candidate,directory/'best.pt')
        else:
            candidate.unlink()
    require((directory/'best.pt').is_file(),'Missing committed best checkpoint')

def save_epoch(directory,ident,model,opt,sched,scaler,history,best,best_epoch,bad,improved):
    state = dict(identity=ident,model=model.state_dict(),epoch=history[-1]['epoch'],best_key=best,
                 best_epoch=best_epoch)
    if improved: atomic_torch(directory/'candidate.pt',state)
    state.update(optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),
                 history=history,bad_epochs=bad,rng=rng_state())
    atomic_torch(directory/'last.pt',state)
    if improved: os.replace(directory/'candidate.pt',directory/'best.pt')

def restore_epoch(directory,ident,model,opt,sched,scaler):
    state = checked_state(directory/'last.pt',ident)
    reconcile_best(directory,state)
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    restore_rng(state['rng'])
    return state['history'],tuple(state['best_key']),state['best_epoch'],state['bad_epochs']

def artifacts(j):
    standard = ['best.pt','history.json','validation.npz','result.json']
    if j['stage']=='eval':
        if (j['fold'],j['seed'])==(0,42): standard = ['training_ref.json','validation.npz','result.json']
        standard += ['test.npz']
    return standard

def completed(j,s0):
    d = folder(j)
    path = d/'job_manifest.json'
    if not path.exists(): return False
    manifest = read_json(path)
    require(manifest['identity']==identity(j,s0),'Run ID collision / protocol change: '+j['run_id'])
    if manifest['status']!='COMPLETED': return False
    names = artifacts(j)
    require(set(manifest['sha256'])==set(names),'Incomplete stage manifest: '+j['run_id'])
    for name in names:
        require((d/name).is_file() and sha_file(d/name)==manifest['sha256'][name], 'Missing/corrupt artifact: '+str(d/name))
    if 'training_ref.json' in names:
        ref = read_json(d/'training_ref.json')
        p = OUT/ref['path']
        require(p.is_file() and sha_file(p)==ref['sha256'],'Missing reused tuning checkpoint')
    return True

def mark(j,s0,status,**extra):
    atomic_json(folder(j)/'job_manifest.json',dict(identity=identity(j,s0),status=status,**extra))

def check_deadline():
    if time.time() >= C['DEADLINE']:
        raise TimeoutError('Session budget reached at an epoch boundary')

def verified_arrays(s0,fold,part,a):
    require(a['ids'].tolist()==list(fold[part]), 'Prediction IDs / order differ')
    require(np.array_equal(s0['images'].loc[a['ids']].grade,a['y']),'Prediction grades differ')
    return metrics(a['y'],a['p'],a['pred'])

def train_job(j,s0,lock=None):
    global RUN_SEED
    RUN_SEED = j['seed']
    seed_all(RUN_SEED)
    d = folder(j)
    ident = identity(j,s0)
    if completed(j,s0): return
    d.mkdir(parents=True,exist_ok=True)
    check_deadline()
    mark(j,s0,'RUNNING')
    m,hp = j['method'],j['hp']
    if j['stage']=='eval':
        require(lock and j['lock_hash']==lock['lock_hash'] and lock['choices'][m]['job']['hp']==hp,'Evaluation requires locked parameters')
    else:
        require(j['stage']=='tune' and (j['fold'],j['seed'])==(0,42),'Tuning must use Fold 0 / 42')
    fold = s0['folds'][j['fold']]
    model = make_model(m,pretrained_state())
    prior,counts = train_prior(s0,fold)
    initial_bias=initialize_coral(model,counts) if m=='CORAL' else None
    reuse = j['stage']=='eval' and (j['fold'],j['seed'])==(0,42)
    if reuse:
        src = lock['choices'][m]['job']
        require(completed(src,s0),'Selected tuning job incomplete')
        best_file = folder(src)/'best.pt'
        state = checked_state(best_file,identity(src,s0))
        model.load_state_dict(state['model'])
        best,best_epoch = state['best_key'],state['best_epoch']
        val = load_npz(folder(src)/'validation.npz')
        atomic_json(d/'training_ref.json',dict(path=str(best_file.relative_to(OUT)),sha256=sha_file(best_file),
                                               history=str((folder(src)/'history.json').relative_to(OUT))))
        del state
    else:
        opt,sched,scaler = optimizer_bundle(model,m,hp)
        train = loader(s0,fold,'train',m)
        valid = loader(s0,fold,'validation',m)
        history,best,best_epoch,bad = [],(-math.inf,-math.inf),-1,0
        if (d/'last.pt').exists():
            history,best,best_epoch,bad = restore_epoch(d,ident,model,opt,sched,scaler)
        for epoch in range(len(history),CFG['epochs']):
            if bad>=CFG['patience']: break
            check_deadline()
            train.batch_sampler.epoch = epoch
            t0 = time.monotonic()
            lr = opt.param_groups[0]['lr']
            bias_lr=opt.param_groups[1]['lr'] if m=='CORAL' else None
            tr = epoch_train(model,train,m,hp,prior,opt,scaler)
            tr['seconds'] = time.monotonic()-t0
            tr['images_per_second'] = tr['samples']/tr['seconds']
            val = infer(model,valid,m)
            vm = verified_arrays(s0,fold,'validation',val)
            key,improved = checkpoint_decision(history,vm,best)
            if improved: best,best_epoch,bad = key,epoch,0
            else: bad += 1
            sched.step(key[0])
            history.append(dict(epoch=epoch,lr=lr,train=tr,validation=vm,score=key[0],
                                improved=improved,bad_epochs=bad,epoch_seconds=time.monotonic()-t0,**resources()))
            if m=='CORAL':
                # Standard ResNet uses model.fc; the CPU fixture returns CoralHead directly.
                coral_head = model.fc if hasattr(model,'fc') else model
                bias=coral_head.bias.detach().cpu().numpy()
                history[-1]['coral_bias_monotone']=bool(np.all(np.diff(bias)<=0))
                history[-1]['coral_bias']=bias.tolist()
                history[-1]['coral_bias_lr']=bias_lr
            save_epoch(d,ident,model,opt,sched,scaler,history,best,best_epoch,bad,improved)
            print(f"{j['run_id']} epoch {epoch+1} QWK={vm['QWK']:.5f} smooth={key[0]:.5f}",flush=True)
        model.load_state_dict(checked_state(d/'best.pt',ident)['model'])
        val = infer(model,valid,m)
        atomic_json(d/'history.json',history)
    vm = verified_arrays(s0,fold,'validation',val)
    result = dict(**ident,best_key=best,best_epoch=best_epoch,best_validation=vm,train_counts=counts,
                  reused=reuse,device=str(DEVICE),physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                  torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,**resources())
    if m=='CORAL':
        result.update(coral_bias_initial=initial_bias,coral_bias_best=coral_head_of(model).bias.detach().cpu().tolist(),
                      bias_lr_mult=hp['bias_lr_mult'],protocol_ref=PROTOCOL_REF)
    if j['stage']=='eval':
        check_deadline()
        t = calibrate(m,val)
        test = infer(model,loader(s0,fold,'test',m),m)
        result['temperature'] = t
        result['test'] = verified_arrays(s0,fold,'test',test)
        for a in [test,val]:
            a['p_scaled'],a['pred_scaled'] = decode(m,a['logits'],t,a['p'])
        result['test_scaled'] = metrics(test['y'],test['p_scaled'],test['pred_scaled'])
        if m=='MEAN_VARIANCE':
            test['pred_round_mean_aux'] = np.rint(test['p'] @ np.arange(K)).astype(int)
            result['round_mean_aux'] = metrics(test['y'],test['p'],test['pred_round_mean_aux'])
        atomic_npz(d/'test.npz',**test)
    atomic_npz(d/'validation.npz',**val)
    atomic_json(d/'result.json',result)
    checks = {name:sha_file(d/name) for name in artifacts(j)}
    mark(j,s0,'COMPLETED',sha256=checks)
    (d/'last.pt').unlink(missing_ok=True)

# Scheduler subprocess và GPU preflight
def available_devices():
    n = torch.cuda.device_count()
    require(n>0,'A CUDA GPU is required for this mode')
    if C['GPU_MODE']=='DUAL': require(n>=2,'DUAL requires two GPUs')
    selected = list(range(min(n,1 if C['GPU_MODE']=='SINGLE' else 2)))
    require(all('T4' in torch.cuda.get_device_name(i) for i in selected),'QĐ31 requires Tesla T4')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    return [visible.split(',')[i].strip() if visible else str(i) for i in selected]

def dispatch(jobs,devices,s0):
    pending = deque(j for j in jobs if j['stage']=='bench' or not completed(j,s0))
    live, idle = {},deque(devices)
    begun = time.monotonic()
    peak_tree = 0
    paused = False
    failure = None
    try:
        while live or (pending and not paused and not failure):
            if time.time()>=C['DEADLINE']: paused=True
            while idle and pending and not paused and not failure:
                j = pending.popleft()
                gpu = idle.popleft()
                d = folder(j)
                d.mkdir(parents=True,exist_ok=True)
                atomic_json(d/'request.json',j)
                stream = (d/'worker.log').open('a',buffering=1)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
                cmd = [sys.executable,__file__,'--config',str(OUT/'session.json'),'--worker',str(d/'request.json')]
                child = subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
                live[gpu] = (child,stream,j)
                LOG.info('GPU %s → %s',gpu,j['run_id'])
            memory = 0
            for gpu,(child,stream,j) in list(live.items()):
                try:
                    proc = psutil.Process(child.pid)
                    for p in [proc,*proc.children(recursive=True)]:
                        try: memory+=p.memory_info().rss
                        except psutil.NoSuchProcess: pass
                except psutil.NoSuchProcess: pass
                rc = child.poll()
                if rc is None: continue
                stream.close()
                del live[gpu]
                idle.append(gpu)
                if rc==75: paused=True
                elif rc:
                    failure = f"{j['run_id']} failed (exit {rc}); see {folder(j) / 'worker.log'}"
                LOG.info('GPU %s finished %s (exit %d)',gpu,j['run_id'],rc)
            peak_tree = max(peak_tree,memory)
            if live: time.sleep(.5)
        if failure: raise RuntimeError(failure)
        if paused: raise TimeoutError('Session paused; saved jobs can resume')
    finally:
        for child,stream,_ in live.values():
            child.terminate()
            child.wait()
            stream.close()
    return dict(wall_seconds=time.monotonic()-begun,peak_worker_tree_rss_bytes=peak_tree)

def benchmark_worker(j,s0):
    global RUN_SEED
    RUN_SEED=j['seed']
    seed_all(RUN_SEED)
    fold=s0['folds'][0]
    model=make_model('CORAL',pretrained_state())
    prior,counts=train_prior(s0,fold)
    initialize_coral(model,counts)
    opt,_,scaler=optimizer_bundle(model,'CORAL',j['hp'])
    dl=loader(s0,fold,'train','CORAL')
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    result=epoch_train(model,dl,'CORAL',j['hp'],prior,opt,scaler)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-t
    atomic_json(folder(j)/'bench.json',dict(**result,elapsed=elapsed,throughput=result['samples']/elapsed,
                batch_size=32,num_workers=dl.num_workers,device=torch.cuda.get_device_name(0),**resources()))

def preflight(s0,devices):
    report={}
    for name,pool in [('single',devices[:1]),('dual',devices[:2])]:
        if name=='dual' and len(pool)<2:
            report[name]={'status':'unavailable','gpu_count':len(devices)}
            break
        jobs=[job('bench','CORAL',0,seed,{'bias_lr_mult':10},trial=i) for i,seed in enumerate([42,43])]
        for j in jobs:j['run_id']+='_'+name
        run=dispatch(jobs,pool,s0)
        epochs=[read_json(folder(j)/'bench.json') for j in jobs]
        report[name]=dict(**run,epochs=epochs,images_per_wall_second=sum(x['samples'] for x in epochs)/run['wall_seconds'])
    if 'wall_seconds' in report['dual']:
        report['speedup']=report['single']['wall_seconds']/report['dual']['wall_seconds']
    atomic_json(OUT/'preflight.json',report)
    print(json.dumps(report,indent=2))

# Tuning Fold 0, seed 42
class BoundaryDecision(RuntimeError):
    pass

def trials(method):
    return [job('tune',method,0,42,hp,i) for i,hp in enumerate(grids()[method])]

def rank_trial(j):
    rec=read_json(folder(j)/'result.json')
    return rec['best_key'][0],-rec['best_validation']['NLL'],-j['trial']

def all_candidates(method):
    base=trials(method)
    winner=max(base,key=rank_trial)
    hp=extension(method,winner['hp'])
    return base if hp is None else base+[job('tune',method,0,42,hp,len(base))]

def tuning(s0,devices):
    path=OUT/'selection_lock_coral_v2.json'
    if path.exists():
        export_tuning_summary(verify_lock(s0,deep=True))
        return
    dispatch([j for m in C['METHODS'] for j in trials(m)],devices,s0)
    choices={m:all_candidates(m) for m in C['METHODS']}
    dispatch([js[-1] for m,js in choices.items() if len(js)>len(grids()[m])],devices,s0)
    lock=make_lock(s0,choices)
    atomic_json(path,lock)
    verify_lock(s0,deep=True)
    export_tuning_summary(lock)

def export_tuning_summary(lock):
    chosen=lock['choices']['CORAL']['job']
    rows=[]
    for j in lock['choices']['CORAL']['candidates']:
        r=read_json(folder(j)/'result.json')
        rows.append(dict(run_id=j['run_id'],bias_lr_mult=j['hp']['bias_lr_mult'],selected=j==chosen,
                         best_epoch=r['best_epoch'],smoothed_QWK=r['best_key'][0],
                         validation_QWK=r['best_validation']['QWK'],validation_NLL=r['best_validation']['NLL'],
                         bias_initial=json.dumps(r['coral_bias_initial']),bias_best=json.dumps(r['coral_bias_best'])))
    atomic_csv(OUT/'tuning_summary.csv',rows)

# Selection lock và xác minh lựa chọn
def make_lock(s0,candidates):
    selections={}
    for method,js in candidates.items():
        require(all(completed(j,s0) for j in js),'Missing candidate')
        winner=max(js,key=rank_trial)
        manifest=read_json(folder(winner)/'job_manifest.json')
        selections[method]=dict(job=winner,rank=rank_trial(winner),candidates=js,
                                best_sha256=manifest['sha256']['best.pt'],
                                validation_sha256=manifest['sha256']['validation.npz'])
    body=dict(complete=True,protocol_ref=PROTOCOL_REF,code_commit=C.get('CODE_COMMIT'),protocol_hash=PROTOCOL,split_sha256=s0['summary']['split_sha256'],
              selected_on='fold0_validation_only',test_used=False,seed=42,freeze_bn=True,
              boundary_axes=C['BOUNDARY_AXES'],choices=selections)
    return dict(**body,lock_hash=digest(body))

def verify_lock(s0,deep=False):
    lock=read_json(OUT/'selection_lock_coral_v2.json')
    body={k:v for k,v in lock.items() if k!='lock_hash'}
    require(isinstance(lock.get('boundary_axes'),dict) and lock.get('lock_hash')==digest(body),'Invalid lock hash')
    require(lock['lock_hash']==digest(body) and lock['complete'] is True and lock['test_used'] is False
            and lock['selected_on']=='fold0_validation_only' and lock['seed']==42
            and lock['freeze_bn'] is True and lock['boundary_axes']==C['BOUNDARY_AXES']
            and set(lock['choices'])==set(C['METHODS'])
            and lock['protocol_ref']==PROTOCOL_REF and lock['code_commit']==C.get('CODE_COMMIT')
            and lock['protocol_hash']==PROTOCOL and lock['split_sha256']==s0['summary']['split_sha256'],
            'Selection lock mismatch')
    if deep:
        expected=make_lock(s0,{m:all_candidates(m) for m in C['METHODS']})
        require(digest(lock)==digest(expected),'Selection lock does not match trial ranking / checkpoint')
    return lock

# Evaluation 5 fold × 3 seed
def eval_jobs(lock):
    return [dict(job('eval',m,f,s,lock['choices'][m]['job']['hp']),lock_hash=lock['lock_hash'])
            for s in C['SEEDS'] for f in range(5) for m in C['METHODS']]

def evaluate(s0,devices):
    lock=verify_lock(s0,deep=True)
    require(re.fullmatch('[0-9a-fA-F]{40}',str(C.get('SELECTION_LOCK_COMMIT'))),
            'QĐ31: nhập commit chứa selection_lock_coral_v2.json đã lưu trước Fold 1')
    jobs=eval_jobs(lock)
    dispatch(jobs,devices,s0)
    require(all(completed(j,s0) for j in jobs),'Evaluation incomplete')
    return aggregate(jobs,s0)

# OOF, 15 khối và kết quả theo mask
def atomic_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    os.replace(tmp,path)

def aggregate(jobs,s0):
    directory=OUT/'summary'
    fold_rows,seed_rows,details=[],[],{}
    predictions={}
    for m in C['METHODS']:
        for seed in C['SEEDS']:
            selected=[j for j in jobs if j['method']==m and j['seed']==seed]
            records=[]
            for j in sorted(selected,key=lambda j:j['fold']):
                a=load_npz(folder(j)/'test.npz')
                f=s0['folds'][j['fold']]
                records.append((f,a))
                for scale in ['raw','scaled']:
                    suffix='' if scale=='raw' else '_scaled'
                    r=metrics(a['y'],a['p'+suffix],a['pred'+suffix])
                    fold_rows.append(dict(method=m,seed=seed,fold=j['fold'],scale=scale,
                                          **{k:v for k,v in r.items() if not isinstance(v,(dict,list))}))
            validate_oof(s0,records)
            arrays={k:np.concatenate([a[k] for _,a in records]) for k in
                    ('ids','y','p','p_scaled','pred','pred_scaled')}
            order=np.argsort(arrays['ids'])
            a={k:v[order] for k,v in arrays.items()}
            atomic_npz(directory/'oof'/f'{m}_s{seed}.npz',**a)
            predictions[m,seed]=a['pred']
            for subset,mask in subgroup_masks(s0,a['ids'].tolist()).items():
                for scale in ['raw','scaled']:
                    suffix='' if scale=='raw' else '_scaled'
                    r=metrics(a['y'][mask],a['p'+suffix][mask],a['pred'+suffix][mask])
                    details[f'{m}/{seed}/{subset}/{scale}']=r
                    seed_rows.append(dict(method=m,seed=seed,subset=subset,scale=scale,
                                          **{k:v for k,v in r.items() if not isinstance(v,(dict,list))}))
    atomic_csv(directory/'fold_seed_metrics.csv',fold_rows)
    atomic_csv(directory/'oof_seed_metrics.csv',seed_rows)
    frame=pd.DataFrame(seed_rows)
    cols=[k for k in frame.columns if k not in ('method','seed','subset','scale','n')]
    means=frame.groupby(['method','subset','scale'])[cols].agg(['mean','std'])
    means.columns=['_'.join(x) for x in means.columns]
    atomic_csv(directory/'oof_mean_sd.csv',means.reset_index().to_dict('records'))
    atomic_json(directory/'metrics_detail.json',details)
    return a['ids'],a['y'],predictions

def import_mvp(s0,ids,y,predictions):
    # Optional inputs: read the MVP's native config.json and predictions/*_oof.npz.
    counts={}
    for method in ['A0','A3','A4','A6','A8','A9','A11','A12','SLACE','CORN']:
        have=[]
        for seed in C['SEEDS']:
            root=C['MVP_ROOTS'].get(str(seed))
            if not root: continue
            root=Path(root)
            path=root/'predictions'/f'{method}_oof.npz'
            if not path.exists(): continue
            meta=read_json(root/'config.json')
            require(meta['config']['seed']==seed and meta['s0']['split_sha256']==s0['summary']['split_sha256'],
                    'MVP OOF seed / split metadata mismatch: '+str(path))
            a=load_npz(path)
            order=np.argsort(a['ids'])
            require(np.array_equal(ids,a['ids'][order]) and np.array_equal(y,a['y'][order]),'MVP OOF alignment')
            metrics(a['y'],a['p'],a['pred'])
            have.append((seed,a['pred'][order]))
        counts[method]=[s for s,_ in have]
        if len(have)==3:
            for seed,p in have: predictions[method,seed]=p
    return counts

# Bootstrap ghép cặp, Holm và biểu đồ CD
def holm(pvalues):
    p=np.asarray(pvalues,float)
    order=np.argsort(p,kind='stable')
    out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def compact_metrics(cm):
    # Accept (...,5,5). Vectorized across resamples, seeds and methods.
    axis=np.arange(K)
    d=np.abs(axis[:,None]-axis)
    obs=(cm*d**2).sum(axis=(-2,-1))
    n=cm.sum(axis=(-2,-1))
    true,pred=cm.sum(-1),cm.sum(-2)
    den=(true[..., :,None]*pred[...,None,:]*d**2).sum(axis=(-2,-1))/n
    fden=true+pred
    f1=np.divide(2*cm.diagonal(axis1=-2,axis2=-1),fden,out=np.zeros_like(true,dtype=float),where=fden>0)
    q=np.divide(obs,den,out=np.full_like(den,np.nan,dtype=float),where=den>0)
    return np.stack([1-q,f1.mean(-1),(cm*(d>=2)).sum(axis=(-2,-1))/n],axis=-1)

def bootstrap_scores(y,preds,reps=2000):
    # [method,seed,image]. Every seed and method receives exactly the same drawn IDs.
    n=len(y)
    codes=(y*K+preds).reshape(-1,n)
    offsets=25*np.arange(len(codes))[:,None]
    def score(ix):
        cm=np.bincount((codes[:,ix]+offsets).ravel(),minlength=25*len(codes)).reshape(*preds.shape[:2],5,5)
        return compact_metrics(cm)
    point=score(np.arange(n))
    rng=np.random.default_rng(20261105)
    boot=np.empty((reps,*point.shape))
    for b in range(reps):
        boot[b]=score(rng.integers(0,n,n))
    return point,boot

def cd_plot(ids,y,methods,predictions,s0,directory):
    from scipy.stats import rankdata,studentized_range
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ranks=[]
    fold_rows=[]
    for f in s0['folds']:
        ix=np.isin(ids,f['test'])
        for seed in C['SEEDS']:
            values=[compact_metrics(np.bincount(y[ix]*5+predictions[m,seed][ix],minlength=25).reshape(5,5))[0] for m in methods]
            ranks.append(rankdata(-np.array(values),method='average'))
            fold_rows.extend(dict(method=m,fold=f['fold'],seed=seed,QWK=v) for m,v in zip(methods,values))
    avg=np.mean(ranks,axis=0)
    n=len(methods)
    cd=float(studentized_range.ppf(.95,n,np.inf)/math.sqrt(2)*math.sqrt(n*(n+1)/(6*len(ranks))))
    order=np.argsort(avg)
    fig,ax=plt.subplots(figsize=(8,max(4,n*.35)))
    ax.scatter(avg[order],range(n),color='#197080')
    ax.set_yticks(range(n),[methods[i] for i in order])
    ax.invert_yaxis()
    ax.hlines(-1,1,1+cd,color='black',linewidth=2)
    ax.text(1+cd/2,-1.2,f'CD = {cd:.2f}',ha='center',fontsize=9)
    ax.set_xlim(.75,n+.25)
    ax.set_xlabel('Mean QWK rank across 15 fold × seed blocks (descriptive)')
    ax.grid(axis='x',alpha=.2)
    fig.tight_layout()
    fig.savefig(directory/'critical_difference.png',dpi=150)
    plt.close(fig)
    atomic_csv(directory/'rank_blocks.csv',fold_rows)
    return dict(cd=cd,n_blocks=len(ranks),mean_ranks=dict(zip(methods,avg)),descriptive_only=True)

def statistics(s0,ids,y,predictions):
    directory=OUT/'summary'
    available=import_mvp(s0,ids,y,predictions)
    methods=list(dict.fromkeys(m for m,_ in predictions))
    refs=[r for r in ('A0','SLACE') if r in methods]
    rank=cd_plot(ids,y,methods,predictions,s0,directory)
    rows=[]
    cis=[]
    masks=subgroup_masks(s0,ids.tolist())
    for subset in ['all','M','exclude_fold0_validation']:
        mask=masks[subset]
        preds=np.stack([[predictions[m,s][mask] for s in C['SEEDS']] for m in methods])
        point,boot=bootstrap_scores(y[mask],preds)
        for i,m in enumerate(methods):
            for j,seed in enumerate(C['SEEDS']):
                vals=boot[:,i,j,0]
                cis.append(dict(method=m,seed=seed,subset=subset,QWK=point[i,j,0],
                           ci_low=np.nanquantile(vals,.025),ci_high=np.nanquantile(vals,.975)))
        for ref in refs:
            ri=methods.index(ref)
            for k,metric in enumerate(['QWK','Macro_F1','far_error']):
                family=[]
                for i,m in enumerate(methods):
                    if i==ri: continue
                    delta=point[i,:,k]-point[ri,:,k]
                    draws=(boot[:,i,:,k]-boot[:,ri,:,k]).mean(1)
                    draws=draws[np.isfinite(draws)]
                    require(len(draws)>0,'No finite paired replicates')
                    p=min(1.,2*(1+min(np.sum(draws<=0),np.sum(draws>=0)))/(1+len(draws)))
                    family.append(dict(method=m,reference=ref,metric=metric,subset=subset,delta=delta.mean(),
                                  delta_s42=delta[0],delta_s43=delta[1],delta_s44=delta[2],
                                  ci_low=np.quantile(draws,.025),ci_high=np.quantile(draws,.975),
                                  p=p,valid_reps=len(draws),same_improvement=bool(np.all(delta<0 if metric=='far_error' else delta>0))))
                for row,padj in zip(family,holm([r['p'] for r in family])):
                    row.update(p_holm=padj,family_size=len(family),family_complete=len(methods)==19,
                               superior_full_family=len(methods)==19 and padj<.05 and row['same_improvement'])
                rows.extend(family)
    atomic_csv(directory/'oof_qwk_ci.csv',cis)
    if rows: atomic_csv(directory/'paired_holm.csv',rows)
    elif (directory/'paired_holm.csv').exists(): (directory/'paired_holm.csv').unlink()
    status='complete_19' if len(methods)==19 else ('partial_reference_family' if refs else 'awaiting_reference_oof')
    atomic_json(directory/'statistics.json',dict(status=status,mvp_seeds=available,rank=rank,
                reps=2000,unit='paired image across three seeds',references=refs,
                p_convention='two-sided percentile tails with add-one correction',methods=methods))
    return status

# Export, session manifest và điều phối MODE
def setup_output():
    # Only a new or marked GD2 root may receive files. All parent datasets are read-only.
    marker='coral_v2_workspace.txt'
    require(OUT != Path('/') and OUT.name not in ('FULL_TRAIN','MVP_AFTER_LOCK'),'Unsafe output root')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/marker).exists():
        require((OUT/marker).read_text()=='aptos-coral-v2','Wrong workspace marker')
    else:
        require(not any(p.name!='.coordinator.lock' for p in OUT.iterdir()), 'Choose a new, empty CORAL v2 OUTPUT_ROOT')
        (OUT/marker).write_text('aptos-coral-v2')
    previous=C.get('RESUME_ROOT')
    if previous:
        src=Path(previous).resolve()
        require((src/marker).is_file() and src!=OUT and src not in OUT.parents and OUT not in src.parents,
                'RESUME_ROOT must be a separate CORAL v2 output root')
        # Copy each absent path atomically. Never replace newer local epoch checkpoints.
        stamp=OUT/'.resume_import.json'
        prior_info=dict(source=str(src),protocol=PROTOCOL)
        if stamp.exists():
            require(read_json(stamp)==prior_info,'Existing work root has a different resume source')
        else:
            require(not (OUT/'jobs').exists() or (OUT/'.importing').is_file(),
                    'Existing jobs: use original RESUME_ROOT or a fresh output directory')
            (OUT/'.importing').touch()
            for p in sorted(src.rglob('*')):
                rel=p.relative_to(src)
                if p.is_symlink() or not p.is_file() or any(x.startswith('.') for x in rel.parts):continue
                if rel.parts[0] not in ('jobs','selection_lock_coral_v2.json','tuning_summary.csv','CORAL_V2_TUNING_manifest.json','cpu_tests.json','preflight.json'):continue
                if p.name.endswith('.tmp'):continue
                dest=OUT/rel
                if dest.exists():continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.import.tmp')
                shutil.copyfile(p,tmp)
                os.replace(tmp,dest)
            atomic_json(stamp,prior_info)
            (OUT/'.importing').unlink(missing_ok=True)

def worker(j):
    global DEVICE
    require(torch.cuda.device_count()==1,'Each worker must see exactly one GPU')
    DEVICE=torch.device('cuda:0')
    torch.cuda.set_device(0)
    s0=load_s0()
    if j['stage']=='bench':
        benchmark_worker(j,s0)
        return 0
    try:
        lock=verify_lock(s0) if j['stage']=='eval' else None
        train_job(j,s0,lock)
    except TimeoutError as exc:
        mark(j,s0,'PAUSED',message=str(exc))
        return 75
    except Exception:
        mark(j,s0,'FAILED',error=traceback.format_exc())
        raise
    return 0

def main(config):
    configure(config)
    if OUT.exists() and not (OUT/'coral_v2_workspace.txt').exists():
        require(not any(OUT.iterdir()),'OUTPUT_ROOT must be a new CORAL v2 directory')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.coordinator.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        setup_output()
        C['DEADLINE']=time.time()+C['SESSION_HOURS']*3600-60*C['STOP_MARGIN_MINUTES']
        atomic_json(OUT/'session.json',C)
        code_dir=OUT/'code'
        code_dir.mkdir(exist_ok=True)
        for file in (Path(__file__),Path(__file__).with_name('mvp_oracle.py'),
                     Path(__file__).with_name('training_code.sha256')):
            shutil.copyfile(file,code_dir/file.name)
        mode=C['MODE']
        manifest=dict(mode=mode,method='CORAL',version='v2',protocol_ref=PROTOCOL_REF,protocol_hash=PROTOCOL,python=platform.python_version(),torch=torch.__version__,
                      torchvision=torchvision.__version__,cuda=torch.version.cuda,numpy=np.__version__,
                      gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                      code_sha256=sha_file(__file__),code_commit=C.get('CODE_COMMIT'),lock_commit=C.get('SELECTION_LOCK_COMMIT'),
                      started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        target=OUT/f'{mode}_manifest.json'
        atomic_json(target,dict(**manifest,status='RUNNING'))
        try:
            if mode=='CPU_TEST':
                run_tests()
            else:
                require(mode in ('GPU_PREFLIGHT','CORAL_V2_TUNING','CORAL_V2_EVAL'),'Unknown MODE')
                require(re.fullmatch('[0-9a-fA-F]{40}',str(C.get('CODE_COMMIT'))),'Commit CORAL v2 code before GPU; enter CODE_COMMIT')
                s0=load_s0()
                manifest['split_sha256']=s0['summary']['split_sha256']
                atomic_json(OUT/'s0_audit.json',s0['summary'])
                if mode=='CORAL_V2_EVAL': verify_lock(s0,deep=True)
                devices=available_devices()
                # Download/check the weights once before workers launch.
                del_weights=pretrained_state()
                del del_weights
                f=s0['folds'][0]
                ids=s0['eligible'] if mode=='CORAL_V2_EVAL' else list(f['train'])+list(f['validation'])
                build_cache(ids,s0)
                if mode=='GPU_PREFLIGHT': preflight(s0,devices)
                elif mode=='CORAL_V2_TUNING': tuning(s0,devices)
                else:
                    data=evaluate(s0,devices)
                    manifest['statistics_status']='deferred_to_final_19_method_benchmark'
                    manifest['eval_runs']=15
                    manifest['oof_files']={p.name:sha_file(p) for p in sorted((OUT/'summary/oof').glob('CORAL_s*.npz'))}
                    require(len(manifest['oof_files'])==3,'Expected exactly three CORAL OOF files')
            atomic_json(target,dict(**manifest,status='COMPLETED'))
        except BoundaryDecision as e:
            atomic_json(target,dict(**manifest,status='AWAITING_BOUNDARY_RULE',reason=str(e)))
            print(str(e),flush=True)
        except TimeoutError as e:
            atomic_json(target,dict(**manifest,status='PAUSED',reason=str(e)))
            print(str(e),flush=True)
        except Exception:
            atomic_json(target,dict(**manifest,status='FAILED',error=traceback.format_exc()))
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--worker')
    args=parser.parse_args()
    cfg=read_json(args.config)
    if args.worker:
        configure(cfg)
        sys.exit(worker(read_json(args.worker)))
    main(cfg)
