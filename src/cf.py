"""Neighborhood CF. Rows are users (U) or movies (I)."""
import numpy as np
from scipy.sparse import csr_matrix

def similarity(x, metric, block=256):
    # Zero means missing, never a rating.
    a = csr_matrix(x, dtype=float)
    mask = a.sign()
    n = a.shape[0]
    out = np.zeros((n,n), 'f')
    if metric == 'cosine':
        means = x.sum(1)/np.maximum(1,mask.getnnz(1))
        z = a - mask.multiply(means[:,None])
        norm = np.sqrt(z.multiply(z).sum(1).A1)
        z = z.multiply(1/np.maximum(norm[:,None],1e-10)).tocsr()
    elif metric == 'pearson':
        sq = a.multiply(a)
    else:
        raise ValueError(metric)
    for start in range(0,n,block):
        b = slice(start,start+block)
        count = (mask[b] @ mask.T).toarray()
        if metric == 'cosine':
            s = (z[b] @ z.T).toarray()
        else:
            # Pearson uses the intersection separately for each pair.
            m = np.maximum(count,1)
            l = (a[b] @ mask.T).toarray()
            r = (mask[b] @ a.T).toarray()
            cov = (a[b] @ a.T).toarray() - l*r/m
            vl = (sq[b] @ mask.T).toarray() - l*l/m
            vr = (mask[b] @ sq.T).toarray() - r*r/m
            den = np.sqrt(vl.clip(0)*vr.clip(0))
            s = np.divide(cov,den,out=np.zeros_like(cov),where=den>1e-8)
        s[count<2] = 0
        out[b] = s.clip(0,1)
    np.fill_diagonal(out,0)
    return out

def predict(x,s,users,items,ks,axis):
    """Top K positive neighbors who actually rated the target. NaN = no support."""
    if axis not in ('U','I') or min(ks)<1:
        raise ValueError('Kiểm tra U/I và K')
    if axis=='I':
        x,users,items = x.T,items,users
    means = x.sum(1)/np.maximum(1,(x>0).sum(1))
    pred = np.full((len(ks),len(users)),np.nan)
    # Group by column: reuse exactly the same eligible neighbors.
    order = items.argsort()
    cols, starts = np.unique(items[order],return_index=True)
    for j,idx in zip(cols,np.split(order,starts[1:])):
        eligible = np.flatnonzero(x[:,j])
        if not eligible.size:
            continue
        residual = x[eligible,j]-means[eligible]
        for pos in range(0,len(idx),512):
            ids = idx[pos:pos+512]
            u = users[ids]
            w = s[np.ix_(u,eligible)]
            top = np.argsort(-w,axis=1,kind='stable')[:,:max(ks)]
            weights = np.take_along_axis(w,top,axis=1)
            num = np.cumsum(weights*residual[top],axis=1)
            den = np.cumsum(weights,axis=1,dtype=float)
            k = np.minimum(ks,top.shape[1])-1
            result = means[u,None]+num[:,k]/np.where(den[:,k]>0,den[:,k],np.nan)
            pred[:,ids] = result.T.clip(.5,5)
    return pred

def hybrid(a,b,alpha):
    if not 0<=alpha<=1:
        raise ValueError('alpha phải thuộc [0,1]')
    return np.where(np.isnan(a),b,np.where(np.isnan(b),a,alpha*a+(1-alpha)*b))
