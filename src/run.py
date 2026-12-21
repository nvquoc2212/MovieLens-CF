from pathlib import Path
import json, hashlib, time, zipfile, os
import pandas as pd
import numpy as np
from .cf import similarity, predict, hybrid

D=Path('data')
R=Path('results')
Z=D/'ml-latest-small.zip'
KS=[5,10,20,30,40,50,75,100]
MODELS=['U_cosine','U_pearson','I_cosine','I_pearson']

def save(df,name):
    p=R/(name+'.csv')
    df.to_csv(p.with_suffix('.tmp'),index=False)
    p.with_suffix('.tmp').replace(p)
    return df

def setup():
    R.mkdir(exist_ok=True)
    if hashlib.sha256(Z.read_bytes()).hexdigest()!='696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436':
        raise ValueError('Cần đúng ml-latest-small.zip kèm dự án')
    with zipfile.ZipFile(Z) as z:
        for name in ['movies','ratings','links','tags']:
            (D/(name+'.csv')).write_bytes(z.read('ml-latest-small/'+name+'.csv'))
    print('OK •',len(pd.read_csv(D/'ratings.csv')),'ratings')

def split():
    df=pd.read_csv(D/'ratings.csv')
    m=pd.read_csv(D/'movies.csv')
    assert not df.isna().any().any() and not df.duplicated(['userId','movieId']).any()
    assert df.movieId.isin(m.movieId).all() and df.rating.isin(np.arange(.5,5.1,.5)).all()
    df=df.sort_values(['userId','timestamp','movieId']).reset_index(drop=True)
    g=df.groupby('userId')
    n=g.rating.transform('size')
    t=g.cumcount()
    df['part']=np.select([t<n*70//100,t<n*85//100],['train','validation'],'test')
    for part,rows in df.groupby('part'):
        rows.to_csv(D/(part+'.csv'),index=False)
    df.to_csv(D/'clean.csv',index=False)
    print(save(df.groupby('part').agg(rows=('rating','size'),users=('userId','nunique'),movies=('movieId','nunique')).reset_index(),'split'))

def load(final=False):
    df=pd.read_csv(D/'clean.csv')
    movies=pd.read_csv(D/'movies.csv').sort_values('movieId').reset_index(drop=True)
    df['i']=pd.Index(movies.movieId).get_indexer(df.movieId)
    df['u']=df.userId-1
    train=df[df.part!='test'] if final else df[df.part=='train']
    q=df[df.part==('test' if final else 'validation')].copy()
    x=np.zeros((610,len(movies)),'f')
    x[train.u,train.i]=train.rating
    assert not x[q.u,q.i].any()
    return x,q,movies

def bases(x,q):
    u,i=q.u.to_numpy(),q.i.to_numpy()
    mean=x.sum()/(x>0).sum()
    result={'Global':np.full(len(q),mean)}
    for name,axis,ids in [('UserMean',1,u),('ItemMean',0,i)]:
        counts=(x>0).sum(axis)
        result[name]=np.where(counts,x.sum(axis)/np.maximum(counts,1),mean)[ids]
    return result

def scores(y,p,base):
    err=np.where(np.isnan(p),base,p)-np.asarray(y)
    return dict(MAE=np.abs(err).mean(),RMSE=np.sqrt((err**2).mean()),coverage=np.isfinite(p).mean())

def baseline():
    x,q,_=load()
    return save(pd.DataFrame([dict(model=k,**scores(q.rating,p,p)) for k,p in bases(x,q).items()]),'baseline')

def compute(x,q,name,ks):
    # Cache each similarity method independently. Never reuse another split.
    h=hashlib.sha256(x.tobytes()+q[['u','i']].to_numpy().tobytes()+str(ks).encode())
    for path in sorted(Path('src').glob('*.py')):
        h.update(path.read_bytes())
    folder=Path(os.environ.get('CF_CACHE','cache'))
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(name+h.hexdigest()[:20]+'.npz')
    if path.exists():
        with np.load(path) as f:
            return f['p'],float(f['seconds'])
    axis,metric=name.split('_')
    print('Running',name,ks,flush=True)
    start=time.perf_counter()
    s=similarity(x if axis=='U' else x.T,metric)
    p=predict(x,s,q.u.to_numpy(),q.i.to_numpy(),ks,axis)
    seconds=time.perf_counter()-start
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,p=p,seconds=seconds)
    tmp.replace(path)
    return p,seconds

def tune(axis):
    x,q,_=load()
    base=bases(x,q)['ItemMean']
    rows=[]
    for name in MODELS:
        if name.startswith(axis):
            p,seconds=compute(x,q,name,KS)
            for k,v in zip(KS,p):
                rows.append(dict(model=name,K=k,grid_seconds=seconds,**scores(q.rating,v,base)))
    return save(pd.DataFrame(rows),'grid_'+axis)

def select():
    grid=pd.concat([tune('U'),tune('I')]).sort_values(['RMSE','K'])
    config={m:int(grid[grid.model==m].iloc[0].K) for m in MODELS}
    x,q,_=load()
    pair=[grid[grid.model.str.startswith(a)].iloc[0].model for a in 'UI']
    a,b=[compute(x,q,m,KS)[0][KS.index(config[m])] for m in pair]
    base=bases(x,q)['ItemMean']
    tab=save(pd.DataFrame([dict(alpha=t,**scores(q.rating,hybrid(a,b,t),base)) for t in np.arange(11)/10]),'alpha')
    best=dict(K=config,pair=pair,alpha=float(tab.loc[tab.RMSE.idxmin(),'alpha']))
    (R/'best.json').write_text(json.dumps(best,indent=2))
    print(best)
    return tab
