from .run import *

def candidates(x,test):
    rng=np.random.default_rng(42)
    extra=[]
    for u,g in test.groupby('u'):
        pool=x[u]==0
        pool[g.i]=False
        extra.extend((u,i) for i in rng.choice(np.flatnonzero(pool),100,replace=False))
    return pd.concat([test,pd.DataFrame(extra,columns=['u','i'])],ignore_index=True)

def rank(q,p):
    a=q[['u','i','rating']].assign(score=p,hit=q.rating>=4)
    relevant=a.groupby('u').hit.sum()
    a=a.sort_values(['u','score','i'],ascending=[True,False,True])
    top=a.groupby('u').head(10).copy()
    top['rank']=top.groupby('u').cumcount()+1
    top['dcg']=top.hit/np.log2(top['rank']+1)
    eligible=relevant[relevant>0]
    hits=top.groupby('u').hit.sum().loc[eligible.index]
    ideal=np.cumsum(1/np.log2(np.arange(2,12)))[eligible.clip(upper=10).values-1]
    return dict(P10=hits.mean()/10,R10=(hits/eligible).mean(),
                NDCG10=(top.groupby('u').dcg.sum().loc[eligible.index]/ideal).mean(),
                users=len(eligible)),top

def evaluate():
    best=json.loads((R/'best.json').read_text())
    x,test,movies=load(True)
    q=candidates(x,test)
    base=bases(x,q)
    fallback=base['ItemMean']
    raw=dict(base)
    elapsed={}
    for name,k in best['K'].items():
        p,elapsed[name]=compute(x,q,name,[k])
        raw[name]=p[0]
    a,b=best['pair']
    raw['Hybrid']=hybrid(raw[a],raw[b],best['alpha'])
    n=len(test)
    log=test[['userId','movieId','rating']].copy()
    rows=[]
    groups=[]
    times=(x>0).sum(1)[test.u]
    for name,p in raw.items():
        row=dict(model=name,seconds=elapsed.get(name),**scores(test.rating,p[:n],fallback[:n]))
        filled=np.where(np.isnan(p),fallback,p)
        log[name]=filled[:n]
        for group,mask in [('low',times<50),('medium',(times>=50)&(times<200)),('high',times>=200)]:
            groups.append(dict(model=name,group=group,n=int(mask.sum()),**scores(test.rating.values[mask],p[:n][mask],fallback[:n][mask])))
        if name in MODELS+['Hybrid']:
            stats,top=rank(q,filled)
            row.update(stats)
            if name=='Hybrid':
                top['userId']=top.u+1
                top['movieId']=movies.movieId.values[top.i]
                save(top.merge(movies,on='movieId'),'sampled_top10')
        rows.append(row)
    rows.append(dict(model='Popularity',**rank(q,(x>0).sum(0)[q.i])[0]))
    save(log,'test_predictions')
    save(pd.DataFrame(groups),'by_activity')
    return save(pd.DataFrame(rows),'test_metrics')
