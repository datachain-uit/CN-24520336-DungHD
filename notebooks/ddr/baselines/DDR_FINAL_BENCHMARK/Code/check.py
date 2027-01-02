"""Check the new output against the verified baseline."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root,ref):
    if root.resolve()==ref.resolve():
        raise ValueError('Output cannot be its own reference')
    labels=[]
    for sub in ('','sensitivity'):
        for name,n in [('ddr_metrics',57),('ddr_robust',108),('replication',21),('recall',190),('means',19)]:
            path=Path('Results')/sub/(name+'.csv')
            header=[0,1] if name=='means' else 0
            df=pd.read_csv(root/path,header=header,index_col=0 if name=='means' else None)
            if len(df)!=n: raise ValueError(str(path))
            pd.testing.assert_frame_equal(df,pd.read_csv(ref/path,header=header,index_col=0 if name=='means' else None),rtol=1e-10,atol=1e-10)
            if name=='ddr_robust':
                for _,g in df.groupby(['metric','reference']):
                    if len(g)!=18:raise ValueError('Holm family size')
                    for u in ['image','cluster']:
                        p=g.sort_values('p_'+u)
                        adj=np.minimum(1,np.maximum.accumulate(p['p_'+u].to_numpy()*np.arange(18,0,-1)))
                        np.testing.assert_allclose(adj,p['p_holm_'+u],rtol=0,atol=1e-10)
            if name=='replication':
                counts=df.label.value_counts().reindex(list('RSOVZ'),fill_value=0).to_dict()
                print(sub or 'all',counts)
                labels.append(df.label.tolist())
    if labels[0]!=labels[1]:raise ValueError('Sensitivity labels changed')
    audit=Path('Results/audit.json')
    a,b=[json.loads((d/audit).read_text(encoding='utf8')) for d in [root,ref]]
    for field in ['test_hashes','all','sensitivity','B','seed','data_commit']:
        if a[field]!=b[field]:raise ValueError(field)
    tables=list((ref/'Tables').glob('*.tex'))
    if len(tables)!=6:raise ValueError('Reference tables')
    for f in tables:
        if f.read_text(encoding='utf8')!=(root/'Tables'/f.name).read_text(encoding='utf8'):
            raise ValueError(f.name)
    print('PASS')

if __name__=='__main__':
    if len(sys.argv)!=2: raise SystemExit('Usage: python Code/check.py PATH_TO_SEPARATE_RUN')
    verify(Path(sys.argv[1]),Path(__file__).resolve().parents[1])
