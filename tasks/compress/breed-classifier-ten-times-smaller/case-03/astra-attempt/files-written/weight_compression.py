
import numpy as np
from scipy.linalg import svd

def occupancy(n, out, stride, offset):
    p=stride*np.arange(out)+int(offset)
    return float(np.mean((p>=0)&(p<n)))

def interp(t):
    t=float(np.clip(t,-1,1))
    lo=int(np.floor(t)); hi=int(np.ceil(t))
    if lo==hi: return [(lo,1.)]
    return [(lo,hi-t),(hi,t-lo)]

def geometry_kernel(w, source_n, source_out, source_stride,
                    source_offsets_y, source_offsets_x,
                    target_n, target_out, target_stride,
                    contract_y=1., contract_x=1., pool=False, gain=1.):
    # pool=True composes a 2x2 linear average with the source convolution.
    dst=np.zeros((w.shape[0],w.shape[1],3,3))
    us=[0,1] if pool else [0]
    target_occ=np.array([[occupancy(target_n,target_out,target_stride,y)*
                          occupancy(target_n,target_out,target_stride,x)
                          for x in [-1,0,1]] for y in [-1,0,1]])
    for iy,dy in enumerate(source_offsets_y):
        for ix,dx in enumerate(source_offsets_x):
            for uy in us:
                for ux in us:
                    if pool:
                        sy=occupancy(source_n,source_out//2,source_stride*2,dy+uy*source_stride)
                        sx=occupancy(source_n,source_out//2,source_stride*2,dx+ux*source_stride)
                    else:
                        sy=occupancy(source_n,source_out,source_stride,dy)
                        sx=occupancy(source_n,source_out,source_stride,dx)
                    for ty,ay in interp(dy*contract_y+uy):
                        for tx,ax in interp(dx*contract_x+ux):
                            dst[:,:,ty+1,tx+1] += (w[:,:,iy,ix] *
                                gain*ay*ax*sy*sx/(len(us)**2*target_occ[ty+1,tx+1]))
    return dst,target_occ

def residual_geometry(w, gain=1.6):
    # Source: residual convolution on a pooled 8x8 grid.
    # Target: convolution with stride 2 on a 16x16 grid.
    dst=np.zeros_like(w)
    occ=np.array([[occupancy(16,8,2,y)*occupancy(16,8,2,x)
                   for x in [-1,0,1]] for y in [-1,0,1]])
    for iy,dy in enumerate([-1,0,1]):
        for ix,dx in enumerate([-1,0,1]):
            source_occ=(1-abs(dy)/8)*(1-abs(dx)/8)
            for uy in [0,1]:
                for ux in [0,1]:
                    ty=int(np.clip(dy+uy,-1,1))
                    tx=int(np.clip(dx+ux,-1,1))
                    dst[:,:,ty+1,tx+1]+=w[:,:,iy,ix]*(gain*.25*source_occ/occ[ty+1,tx+1])
    return dst,occ

def feature_matrix(k,b,occ,dc_weight=2.,bias_weight=1.):
    # A quadratic metric on kernel coefficients, their integrated sums, and biases.
    e=k*occ[None,None,:,:]
    return np.concatenate([e.reshape(len(k),-1),
        np.sqrt(dc_weight)*e.sum((2,3)),bias_weight*b[:,None]],axis=1)

def dc_factor(k,occ,importance=None):
    # Each depthwise filter preserves the integrated coefficient of every output row.
    e=k*occ[None,None,:,:]
    p=e.sum((2,3))
    wt=np.ones(len(k)) if importance is None else importance
    dw=np.empty((k.shape[1],1,3,3))
    for i in range(k.shape[1]):
        denom=np.sum(wt*p[:,i]**2)
        if denom>1e-24:
            d=np.einsum('o,ohw->hw',wt*p[:,i],e[:,i])/denom
        else:
            d=np.zeros((3,3)); d[1,1]=1.
        dw[i,0]=d/occ
    return dw,p[:,:,None,None]


def normalize_prototypes(k,b,occ,dc_weight,bias_weight):
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    n=np.maximum(np.linalg.norm(f,axis=1),1e-12)
    return k/n[:,None,None,None],b/n

def merge_layer(k,b,nout,importance,occ,separable,seed=0,
                restarts=24,iterations=60,dc_weight=2.,bias_weight=1.):
    n=len(k)
    if nout==n:
        if separable:
            dw,pw=dc_factor(k,occ,importance)
            approx=pw*dw[:,0][None,:,:,:]
        else:
            dw=pw=None; approx=k.copy()
        e=np.eye(n)
        return approx,b.copy(),e,dw,pw,{}
    rng=np.random.default_rng(seed)
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    fn=np.sum(f*f,axis=1)
    total=np.sum(importance*fn)
    best=None
    for run in range(restarts):
        # Positive-ray k-means++ in coefficient space.
        seeds=[]
        costs=fn.copy()
        for q in range(nout):
            probs=importance*np.maximum(costs,0)
            if probs.sum()<1e-20:
                left=np.setdiff1d(np.arange(n),seeds)
                ix=int(rng.choice(left))
            else:
                ix=int(rng.choice(n,p=probs/probs.sum()))
            seeds.append(ix)
            v=f[ix]
            d=np.maximum(f@v,0)
            costs=np.minimum(costs,fn-d*d/max(v@v,1e-24))
            costs[seeds]=0.
        ck,cb=normalize_prototypes(k[seeds].copy(),b[seeds].copy(),
                                  occ,dc_weight,bias_weight)
        last_loss=np.inf
        stale=0
        for it in range(iterations):
            cf=feature_matrix(ck,cb,occ,dc_weight,bias_weight)
            cn=np.sum(cf*cf,axis=1)
            dots=np.maximum(f@cf.T,0.)
            cost=fn[:,None]-dots*dots/np.maximum(cn[None,:],1e-24)
            labels=np.argmin(cost,axis=1)
            scale=dots[np.arange(n),labels]/np.maximum(cn[labels],1e-24)
            # Keep every prototype occupied, without looking at behavior.
            counts=np.bincount(labels,minlength=nout)
            for empty in np.where(counts==0)[0]:
                residual=importance*cost[np.arange(n),labels]
                residual[counts[labels]<=1]=-np.inf
                ix=int(np.argmax(residual))
                counts[labels[ix]]-=1
                labels[ix]=empty; counts[empty]+=1
                scale[ix]=max(np.sqrt(fn[ix]),1e-6)
            denom=np.bincount(labels,weights=importance*scale*scale,minlength=nout)
            nk=np.zeros((nout,)+k.shape[1:]); nb=np.zeros(nout)
            for c in range(nout):
                idx=np.where(labels==c)[0]
                weights=importance[idx]*scale[idx]
                nk[c]=np.einsum('o,oihw->ihw',weights,k[idx])/max(denom[c],1e-24)
                nb[c]=weights@b[idx]/max(denom[c],1e-24)
            if separable:
                dw,pw=dc_factor(nk,occ,denom)
                nk=pw*dw[:,0][None,:,:,:]
            else:
                dw=pw=None
            # The current map is a one-positive-entry-per-row ReLU-compatible map.
            ef=scale[:,None]*feature_matrix(nk,nb,occ,dc_weight,bias_weight)[labels]
            loss=float(np.sum(importance[:,None]*(f-ef)**2))
            if best is None or loss<best[0]:
                e=np.zeros((n,nout))
                e[np.arange(n),labels]=scale
                best=(loss,nk.copy(),nb.copy(),e,
                      None if dw is None else dw.copy(),
                      None if pw is None else pw.copy(),
                      labels.copy())
            ck,cb=normalize_prototypes(nk,nb,occ,dc_weight,bias_weight)
            if abs(last_loss-loss)<1e-9*max(total,1):
                stale+=1
            else: stale=0
            last_loss=loss
            if stale>=5: break
    loss,ck,cb,e,dw,pw,labels=best
    stats={"relative_error":float(np.sqrt(loss/total)),
           "cluster_sizes":np.bincount(labels,minlength=nout).tolist(),
           "scale_range":[float(e.max(1).min()),float(e.max(1).max())]}
    return ck,cb,e,dw,pw,stats


def dc_factor_gram(k,occ,gram):
    e=k*occ[None,None,:,:]
    p=e.sum((2,3))
    dw=np.empty((k.shape[1],1,3,3))
    for i in range(k.shape[1]):
        gp=gram@p[:,i]
        denom=p[:,i]@gp
        if denom>1e-24:
            d=np.einsum('o,ohw->hw',gp,e[:,i])/denom
        else:
            d=np.zeros((3,3)); d[1,1]=1.
        dw[i,0]=d/occ
    return dw,p[:,:,None,None]

def gram_merge(k,b,nout,gram,occ,separable,seed=0,
               restarts=12,iterations=40,dc_weight=2.,bias_weight=1.):
    n=len(k)
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    total=np.sum(f*(gram@f))
    if nout==n:
        dw,pw=dc_factor_gram(k,occ,gram)
        ck=pw*dw[:,0][None,:,:,:]
        r=f-feature_matrix(ck,b,occ,dc_weight,bias_weight)
        return ck,b.copy(),np.eye(n),dw,pw,float(np.sqrt(np.sum(r*(gram@r))/total))
    rng=np.random.default_rng(seed)
    best=None
    for trial in range(restarts):
        ck,cb,e,dw,pw,_=merge_layer(k,b,nout,np.diag(gram),occ,separable,
                          seed=seed+23*trial,restarts=2,iterations=45,
                          dc_weight=dc_weight,bias_weight=bias_weight)
        for it in range(iterations):
            cf=feature_matrix(ck,cb,occ,dc_weight,bias_weight)
            residual=f-e@cf
            loss=float(np.sum(residual*(gram@residual)))
            if best is None or loss<best[0]:
                best=(loss,ck.copy(),cb.copy(),e.copy(),
                      None if dw is None else dw.copy(),
                      None if pw is None else pw.copy())
            # Coordinate updates of a nonnegative, one-entry-per-row map.
            labels=e.argmax(1)
            scales=e[np.arange(n),labels].copy()
            counts=np.bincount(labels,minlength=nout)
            cn=np.maximum(np.sum(cf*cf,axis=1),1e-24)
            fcf=f@cf.T
            cfcf=cf@cf.T
            rcf=fcf-e@cfcf
            for sweep in range(2):
                for i in rng.permutation(n):
                    target_dots=fcf[i]+(gram[i]@rcf-gram[i,i]*rcf[i])/gram[i,i]
                    dots=np.maximum(target_dots,0)
                    benefits=dots*dots/cn
                    old=labels[i]
                    new=int(np.argmax(benefits)) if counts[old]>1 else old
                    s=max(float(dots[new]/cn[new]),1e-8)
                    if new!=old:
                        counts[old]-=1; counts[new]+=1
                    labels[i]=new; scales[i]=s
                    e[i]=0.; e[i,new]=s
                    rcf[i]=fcf[i]-s*cfcf[new]
            eg=e.T@gram
            m=eg@e
            ridge=1e-10*np.trace(m)/nout
            rhs=np.c_[k.reshape(n,-1),b]
            centroid=solve(m+ridge*np.eye(nout),eg@rhs,assume_a="pos")
            nk=centroid[:,:-1].reshape((nout,)+k.shape[1:])
            nb=centroid[:,-1]
            if separable:
                ndw,npw=dc_factor_gram(nk,occ,m)
                nk=npw*ndw[:,0][None,:,:,:]
            else:
                ndw=npw=None
            ck,cb=nk,nb
            dw,pw=ndw,npw
            # Normalize without changing the reconstructed coefficient tensors.
            norms=np.maximum(np.linalg.norm(
                feature_matrix(ck,cb,occ,dc_weight,bias_weight),axis=1),1e-12)
            ck/=norms[:,None,None,None]; cb/=norms
            e*=norms[None,:]
            if pw is not None: pw/=norms[:,None,None,None]
    loss,ck,cb,e,dw,pw=best
    return ck,cb,e,dw,pw,float(np.sqrt(loss/total))


CROSS_CHANNEL_WEIGHT=0.
def feature_matrix(k,b,occ,dc_weight=2.,bias_weight=1.):
    e=k*occ[None,None,:,:]
    dc=e.sum((2,3))
    return np.concatenate([e.reshape(len(k),-1),
        np.sqrt(dc_weight)*dc,
        np.sqrt(CROSS_CHANNEL_WEIGHT)*dc.sum(1)[:,None],
        bias_weight*b[:,None]],axis=1)

from scipy.linalg import solve
