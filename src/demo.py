from .run import *
from IPython.display import display
import ipywidgets as w

def recommend(user=1,mode='Hybrid',metric='cosine',k=20,alpha=.4,n=10):
    x,_,movies=load(True)
    u=user-1
    if not 0<=u<len(x):
        raise ValueError('userId từ 1 đến 610')
    seen=movies.assign(rating=x[u]).query('rating > 0')
    print('Lịch sử Train + Validation •',len(seen),'phim')
    display(seen.nlargest(5,'rating'))
    q=pd.DataFrame(dict(i=np.flatnonzero(x[u]==0),u=u))
    p={}
    for axis in ('UI' if mode=='Hybrid' else mode):
        s=similarity(x if axis=='U' else x.T,metric)
        if axis=='U':
            print('User gần nhất:',(np.argsort(-s[u])[:5]+1)[np.sort(s[u])[-5:][::-1]>0])
        else:
            i=seen.rating.idxmax()
            print('Phim gần',movies.title[i])
            display(movies.assign(sim=s[i]).query('sim > 0').nlargest(5,'sim'))
        p[axis]=predict(x,s,q.u.to_numpy(),q.i.to_numpy(),[k],axis)[0]
        q[axis]=p[axis]
        del s
    v=hybrid(p['U'],p['I'],alpha) if mode=='Hybrid' else p[mode]
    q['fallback']=np.isnan(v)
    q['score']=np.where(q.fallback,bases(x,q)['ItemMean'],v)
    print('Top toàn danh mục chưa đánh giá • U/I là điểm từng nhánh, fallback là dùng trung bình phim.')
    return q.nlargest(n,'score').join(movies,on='i').drop(columns=['u','i'])
def demo():
    from IPython import get_ipython
    if get_ipython() is None:
        return
    @w.interact_manual(user=w.BoundedIntText(value=1,min=1,max=610),mode=['Hybrid','U','I'],
                       metric=['cosine','pearson'],k=(5,100,5),alpha=(0.,1.,.1),n=[5,10,15,20])
    def show(user=1,mode='Hybrid',metric='cosine',k=20,alpha=.4,n=10):
        display(recommend(user,mode,metric,k,alpha,n))
