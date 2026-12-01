# WHY: Define weight-tensor compression routines; no network inputs or activations are computed.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
code = r'''
import numpy as np
from scipy.linalg import solve

def kernel_projection(src, dst, length=1.5):
    """Low-frequency-weighted coefficient projection, with exact DC gain."""
    src=np.asarray(src,float); dst=np.asarray(dst,float)
    K=lambda a,b: np.exp(-np.abs(a[:,None]-b[None,:])/length)
    p=np.linalg.solve(K(dst,dst)+1e-9*np.eye(len(dst)),K(dst,src))
    p+=(1-p.sum(0))[None,:]/len(dst)
    return p

def spatial_metric(h,w,length):
    p=np.array([(y,x) for y in range(h) for x in range(w)],float)
    R=np.exp(-np.abs(p[:,None,:]-p[None,:,:]).sum(2)/length)
    return np.linalg.cholesky(R+1e-9*np.eye(h*w))

def conv_geometry(w,b,length=1.,bias_weight=1.):
    n,c,h,k=w.shape
    L=spatial_metric(h,k,length)
    return np.concatenate([(w.reshape(n,c,-1)@L).reshape(n,-1),
                           bias_weight*b[:,None]],axis=1)

def dense_geometry(w,b,bias_weight=1.):
    n,c,h,k=w.shape
    dc=w.sum((2,3))
    residual=w-dc[:,:,None,None]/(h*k)
    return np.concatenate([dc, (residual*np.sqrt(h*k)*.5).reshape(n,-1),
                           bias_weight*b[:,None]],axis=1)

def sparse_positive_coeff(M,U,min_pair_cos=.25):
    """Best nonnegative one/two-ray weight reconstruction with angular restriction."""
    G=U@U.T
    d=np.maximum(np.diag(G),1e-15)
    C=M@U.T
    cp=np.maximum(C,0)
    single=cp*cp/d[None,:]
    j=single.argmax(1)
    n,k=C.shape
    P=np.zeros((n,k))
    P[np.arange(n),j]=cp[np.arange(n),j]/d[j]
    best=single[np.arange(n),j].copy()
    for a in range(k):
        for b in range(a+1,k):
            ab=G[a,b]
            if ab/np.sqrt(d[a]*d[b])<min_pair_cos: continue
            det=d[a]*d[b]-ab*ab
            if det<1e-8*d[a]*d[b]: continue
            ca,cb=C[:,a],C[:,b]
            pa=(d[b]*ca-ab*cb)/det
            pb=(d[a]*cb-ab*ca)/det
            score=pa*ca+pb*cb
            good=(pa>0)&(pb>0)&(score>best+1e-12)
            if np.any(good):
                P[good]=0
                P[good,a]=pa[good];P[good,b]=pb[good]
                best[good]=score[good]
    return P

def cone_factor(geometry, actual, count, importance=None,
                restarts=3, iterations=65, min_pair_cos=.25, seed=0):
    """Optimize a mismatch between supplied weight tensors only."""
    M=np.asarray(geometry,float)
    A=np.asarray(actual,float)
    n,d=M.shape
    weights=np.ones(n) if importance is None else np.asarray(importance,float)**2
    weights=weights/max(weights.mean(),1e-15)
    norms=np.maximum(np.linalg.norm(M,axis=1),1e-12)
    rays=M/norms[:,None]
    best=None
    for restart in range(restarts):
        rng=np.random.default_rng(seed+restart*101)
        selected=[]
        err=weights*norms**2
        first=int(np.argmax(err)) if restart==0 else int(rng.choice(n,p=err/err.sum()))
        selected.append(first)
        for t in range(1,count):
            cos=np.maximum(rays@rays[selected].T,0)
            dist=weights*norms**2*(1-(cos*cos).max(1))
            dist[selected]=0
            if restart==0:
                nxt=int(np.argmax(dist))
            else:
                dist=np.maximum(dist,0)
                nxt=int(rng.choice(n,p=dist/dist.sum())) if dist.sum()>0 else next(i for i in range(n) if i not in selected)
            selected.append(nxt)
        U=rays[selected].copy()
        prev=np.inf
        for it in range(iterations):
            P=sparse_positive_coeff(M,U,min_pair_cos)
            gram=P.T@(weights[:,None]*P)
            ridge=max(np.trace(gram)/count,1e-12)*1e-7
            U=solve(gram+ridge*np.eye(count),P.T@(weights[:,None]*M),
                    assume_a='pos',check_finite=False)
            un=np.maximum(np.linalg.norm(U,axis=1),1e-12)
            U/=un[:,None];P*=un[None,:]
            loss=float(np.sum(weights[:,None]*(M-P@U)**2))
            if best is None or loss<best[0]:
                best=(loss,P.copy(),U.copy(),restart,it)
            if abs(prev-loss)<1e-9*max(1,loss): break
            prev=loss
    loss,P,U,restart,it=best
    gram=P.T@(weights[:,None]*P)
    ridge=max(np.trace(gram)/count,1e-12)*1e-7
    B=solve(gram+ridge*np.eye(count),P.T@(weights[:,None]*A),
            assume_a='pos',check_finite=False)
    rel=np.sqrt(loss/max(np.sum(weights[:,None]*M*M),1e-30))
    return P,B,dict(relative_weight_error=float(rel),restart=restart,iteration=it,
                    mean_decoder_support=float(np.mean((P>1e-9).sum(1))))

def compress_conv(w,b,count,importance,length=1.,bias_weight=1.,seed=0,
                  restarts=3,iterations=65,min_pair_cos=.25):
    shape=w.shape[1:]
    M=conv_geometry(w,b,length,bias_weight)
    A=np.concatenate([w.reshape(len(b),-1),b[:,None]],1)
    P,B,info=cone_factor(M,A,count,importance,restarts,iterations,min_pair_cos,seed)
    return B[:,:-1].reshape((count,)+shape),B[:,-1],P,info

def smooth_hinge_fold(b,row_norm,center_offset=0.):
    # The fixed scalar surrogate is q_t(z)=(z+sqrt(z*z+t*t))/2.
    # Symbolically linearize q_t(b+v) around v=center_offset.
    c=b+center_offset
    r=np.sqrt(c*c+np.maximum(row_norm,1e-8)**2)
    slope=.5*(1+c/r)
    bias=.5*(c+r)-slope*center_offset
    return slope,bias

def source_importance(Z):
    F=Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True)
    head=np.sqrt(np.sum(F*F,axis=0))
    imp=np.sqrt((Z['fc1_w']**2).T@(head**2))
    out={}
    for i in [6,5,4,3,2,1]:
        out[i]=imp
        w=Z[f'conv{i}_w']
        if i==4:
            a=np.zeros((96,96,3,3))
            for g in range(4):
                a[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
            a[:,:,1,1]+=np.eye(96)
        else: a=w
        imp=np.sqrt(np.einsum('o,oihw->i',imp**2,a*a))
    return out,head
'''
open('/work/weight_design.py','w').write(code)
print('Saved weight-only design routines.')
