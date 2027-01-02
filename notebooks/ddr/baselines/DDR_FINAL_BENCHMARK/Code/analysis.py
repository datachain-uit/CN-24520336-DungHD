"""DDR exploratory analysis. Run from the input snapshot root using python analysis.py."""
from pathlib import Path
import numpy as np,pandas as pd, time,hashlib,json,sys
from scipy.sparse import coo_matrix
import scipy
D=Path('notebooks/ddr')
R=D/'baselines/FULL_TRAIN/ddr_19'
A=Path('notebooks/aptos/baselines/APTOS_FINAL_BENCHMARK_NEW/APTOS_FINAL_BENCHMARK_V2')
O=Path('Results');O.mkdir(exist_ok=False)
B=10000;BOOTSTRAP_SEED=20261105;BOOT_BATCH=64
DIST=np.abs(np.arange(5)[:,None]-np.arange(5))
def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def compact(cm):
    n=cm.sum(axis=(-2,-1)); t=cm.sum(-1); p=cm.sum(-2)
    den=(t[..., :,None]*p[...,None,:]*DIST**2).sum(axis=(-2,-1))/n
    obs=(cm*DIST**2).sum(axis=(-2,-1))
    q=1-np.divide(obs,den,out=np.full_like(den,np.nan,dtype=float),where=den>0)
    f=div(2*cm.diagonal(axis1=-2,axis2=-1),t+p).mean(-1)
    return np.stack([q,f,(cm*(DIST>=2)).sum(axis=(-2,-1))/n],axis=-1)
def bootstrap(y,preds,groups=None,reps=B,seed=BOOTSTRAP_SEED,batch=BOOT_BATCH,verbose=True):
    y=np.asarray(y,int);preds=np.asarray(preds,int);n=len(y)
    assert preds.ndim==3 and preds.shape[-1]==n and n>0
    codes=(y*5+preds).reshape(-1,n); k=codes.shape[0]
    # One sparse row per confusion cell, one column per sampled unit.
    g=np.arange(n) if groups is None else np.unique(groups,return_inverse=True)[1]
    u=int(g.max())+1
    mat=coo_matrix((np.ones(k*n,dtype=np.int32),((codes+25*np.arange(k)[:,None]).ravel(),np.tile(g,k))),shape=(25*k,u)).tocsr()
    def score(w):
        cm=(mat@w).T.reshape(-1,*preds.shape[:2],5,5)
        return np.concatenate([compact(cm),np.divide(cm.diagonal(axis1=-2,axis2=-1),cm.sum(-1),out=np.full(cm.shape[:-1],np.nan),where=cm.sum(-1)>0)],axis=-1)
    point=score(np.ones((u,1),dtype=np.int32))[0]
    rng=np.random.default_rng(seed); boot=np.empty((reps,*point.shape),dtype=np.float64)
    start=time.perf_counter(); next_log=0
    for i in range(0,reps,batch):
        size=min(batch,reps-i);w=np.stack([np.bincount(rng.integers(0,u,u),minlength=u) for _ in range(size)],axis=1).astype(np.int32)
        boot[i:i+size]=score(w)
        if verbose and i+size>=next_log:
            print(f'  {i+size}/{reps} draws | {time.perf_counter()-start:.1f}s',flush=True); next_log+=max(1,reps//5)
    return point,boot

def tails(draws):
    draws=draws[np.isfinite(draws)];assert len(draws)>0
    return min(1.,2*(1+min((draws<=0).sum(),(draws>=0).sum()))/(1+len(draws)))
def holm(p):
    p=np.asarray(p,float);assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    order=np.argsort(p,kind='stable');out=np.empty_like(p);out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out


def read(p):return pd.read_csv(p)
metrics=['QWK','Macro_F1','far_error']
df=read(R/'run_metrics.csv').sort_values(['method','seed']).reset_index(drop=True)
names=list(df.method.unique());assert len(names)==19 and len(df)==57
assert list(df.seed)==[42,43,44]*19
apt=read(A/'robust_conclusions.csv').query("subset=='all'")
keys=['method','reference','metric']
assert len(apt)==108 and not apt.duplicated(keys).any()
targets=apt[apt.decision.str.startswith('robust_')][keys+['decision','delta_image']].rename(columns={'decision':'apt_decision','delta_image':'apt_delta'})
assert len(targets)==21
preds=[]; hashes={}
for r in df.itertuples():
 tag=f'{r.method}_s{r.seed}'; f=R/'runs'/tag/'test.npz'
 hashes[tag]=hashlib.sha256(f.read_bytes()).hexdigest()
 assert hashes[tag]==json.loads((f.parent/'done.json').read_text())['hashes']['test.npz']
 with np.load(f,allow_pickle=False) as z:
  order=np.argsort(z['ids']); ids=z['ids'][order]; y=z['y'][order].astype(int)
  if not preds:I,Y=ids,y
  assert len(set(ids))==3759 and np.array_equal(I,ids) and np.array_equal(Y,y)
  preds.append(z['pred'][order].astype(int))
P=np.stack(preds).reshape(19,3,-1)
assert np.isin(P,range(5)).all()
par={}
def find(x):
 par.setdefault(x,x)
 if par[x]!=x:par[x]=find(par[x])
 return par[x]
review=read(D/'data_quality/review_69.csv')[['case','id_i','id_j']].merge(read(D/'data_quality/manual_review.csv'),on='case',validate='1:1')
assert len(review)==69 and (review.manual_decision=='SAME').sum()==63
for t in [read(D/'audit/exact_pairs.csv'),review.query("manual_decision=='SAME'")]:
 for r in t.itertuples():
  u,v=find(r.id_i),find(r.id_j);par[max(u,v)]=min(u,v)
groups=np.array([find(x) for x in I])
mask=~np.isin(I,read(D/'data_quality/sensitivity_exclude_test.csv').id_i)
assert mask.sum()==3749
meta=dict(data_commit='4c2d9f44d95634f6a3ee19091912bc572374e749',workspace_plan_commit='ac0b55397fd9baabb6d38ab4198645082892ba0f',B=B,seed=BOOTSTRAP_SEED,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,python=sys.version,test_hashes=hashes)
for sub,keep in [('all',np.ones(len(I),bool)),('sensitivity',mask)]:
 out=O if sub=='all' else O/sub;out.mkdir(exist_ok=True)
 counts=np.unique(groups[keep],return_counts=True)[1]
 meta[sub]=dict(n=int(keep.sum()),clusters=len(counts),multi=int((counts>1).sum()),largest=int(counts.max()),grade=np.bincount(Y[keep]).tolist())
 print(sub,meta[sub],flush=True)
 rows={};rec=[]
 for unit,g in [('image',None),('cluster',groups[keep])]:
  point,boot=bootstrap(Y[keep],P[:,:,keep],g,verbose=False)
  assert np.isfinite(boot[:,:,:,:3]).all()
  print(unit,'done',flush=True)
  if unit=='image':
   table=df[['method','seed']].copy()
   table[metrics]=point[:,:,:3].reshape(57,3)
   if sub=='all':
    print('max discrepancy',np.max(np.abs(table[metrics].values-df[metrics].values)),flush=True)
    assert np.allclose(table[metrics],df[metrics],atol=1e-7)
    table[['ECE15','ECE15_scaled']]=df[['ECE15','ECE15_scaled']]
   table.to_csv(out/'ddr_metrics.csv',index=False)
   table.groupby('method').agg({c:['mean','std'] for c in table.columns[2:]}).to_csv(out/'means.csv')
  for i,m in enumerate(names):
   for j in range(5):
    vals=boot[:,i,:,3+j].mean(1);lo,hi=np.nanquantile(vals,[.025,.975])
    rec.append(dict(method=m,unit=unit,grade=j,recall=point[i,:,3+j].mean(),low=lo,high=hi,valid=np.isfinite(vals).sum()))
  for ref in ['A0','SLACE']:
   ri=names.index(ref)
   for k,metric in enumerate(metrics):
    family=[]
    for i,m in enumerate(names):
     if m==ref:continue
     d=point[i,:,k]-point[ri,:,k];draw=(boot[:,i,:,k]-boot[:,ri,:,k]).mean(1)
     row=rows.setdefault((m,ref,metric),dict(method=m,reference=ref,metric=metric,subset=sub))
     row['delta_'+unit]=d.mean()
     for seed,v in zip([42,43,44],d):row['delta_s'+str(seed)]=v
     row['p_'+unit]=tails(draw);row['ci_low_'+unit],row['ci_high_'+unit]=np.quantile(draw,[.025,.975])
     family.append(row)
    assert len(family)==18
    for row,p in zip(family,holm([r['p_'+unit] for r in family])):row['p_holm_'+unit]=p
 for r in rows.values():
  d=np.array([r['delta_s'+str(i)] for i in [42,43,44]])*(-1 if r['metric']=='far_error' else 1)
  sig=max(r['p_holm_image'],r['p_holm_cluster'])<.05
  r['decision']='robust_better' if sig and min(d)>0 else 'robust_worse' if sig and max(d)<0 else 'insufficient_evidence'
 res=pd.DataFrame(rows.values());assert len(res)==108
 res.to_csv(out/'ddr_robust.csv',index=False);pd.DataFrame(rec).to_csv(out/'recall.csv',index=False)
 rep=targets.merge(res,on=keys,validate='1:1');assert len(rep)==21
 rep['label']=['R' if r.decision==r.apt_decision else 'V' if r.decision.startswith('robust_') else 'S' if r.apt_delta*r.delta_image>0 else 'O' if r.apt_delta*r.delta_image<0 else 'Z' for r in rep.itertuples()]
 rep.to_csv(out/'replication.csv',index=False)
 print(pd.crosstab(rep.apt_decision,rep.label),flush=True)
(O/'audit.json').write_text(json.dumps(meta,indent=2))
