# WHY: Factor weight-derived motifs through sparse convolutional dictionaries; no source-network evaluation or behavioral targets.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import lsmr
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter
A=np.load("/work/weights_copy.npz")
def matconv(w,ins,outs,stride=1,pad=(0,0),dilation=1,groups=1):
    co,cig,kh,kw=w.shape
    ci=cig*groups; ih,iw=ins; oh,ow=outs
    yy,xx=np.indices((oh,ow)); yy=yy.ravel();xx=xx.ravel()
    coind=np.arange(co); ciind=np.arange(cig)
    rows=[];cols=[];vals=[]
    for ky in range(kh):
        iy=yy*stride-pad[0]+ky*dilation
        for kx in range(kw):
            ix=xx*stride-pad[1]+kx*dilation
            v=(iy>=0)&(iy<ih)&(ix>=0)&(ix<iw)
            p=np.flatnonzero(v); k=(iy[v]*iw+ix[v])
            row=coind[:,None,None]*(oh*ow)+p[None,None,:]
            cin=(coind//(co//groups))[:,None]*cig+ciind[None,:]
            col=cin[:,:,None]*(ih*iw)+k[None,None,:]
            shape=(co,cig,len(p))
            rows.append(np.broadcast_to(row,shape).ravel())
            cols.append(np.broadcast_to(col,shape).ravel())
            vals.append(np.broadcast_to(w[:,:,ky,kx,None],shape).ravel())
    return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(co*oh*ow,ci*ih*iw)).tocsr()
def nnfactor(B,target,bias,reg=0.03,niter=160):
    # Convex nonnegative ridge factorization of supplied matrix and weight-derived target.
    B=csr_matrix(B); bt=B.T.tocsr()
    rhs=target-bias[:,None]
    lam=reg*np.asarray(B.power(2).sum(0)).mean()
    q=np.ones((B.shape[1],1))
    for _ in range(16):
        q=bt@(B@q);q/=np.linalg.norm(q)+1e-20
    L=float((q.T@(bt@(B@q)))[0,0])+lam
    v=np.maximum(bt@rhs,0)/(L+1e-20); y=v.copy();t=1.
    for _ in range(niter):
        nv=np.maximum(y-(bt@(B@y-rhs)+lam*y)/L,0)
        nt=(1+np.sqrt(1+4*t*t))/2
        y=nv+(t-1)/nt*(nv-v)
        v=nv;t=nt
    return v
F=A["fc2_w"]-A["fc2_w"].mean(0)
H=np.maximum(F,0).T/np.sqrt(np.mean(F*F))
g=nnfactor(A["fc1_w"],H,A["fc1_b"],reg=.03,niter=500)
res={"g":g}
d=np.broadcast_to(g[:,None,None,:],(128,8,8,12)).copy().reshape(-1,12)
for i in range(6,0,-1):
    if i==6: ins=outs=(8,8); kw=dict(pad=(3,0))
    elif i==5: ins=outs=(8,8); kw=dict(pad=(0,3))
    elif i==4: ins=outs=(8,8); kw=dict(pad=(1,1),groups=4)
    elif i==3:
        d=d.reshape(96,8,8,12).repeat(2,axis=1).repeat(2,axis=2).reshape(-1,12)
        ins=outs=(16,16);kw=dict(pad=(2,2),dilation=2)
    elif i==2: ins=(32,32);outs=(16,16);kw=dict(pad=(2,1),stride=2)
    else: ins=(64,64);outs=(32,32);kw=dict(pad=(1,2),stride=2)
    B=matconv(A[f"conv{i}_w"],ins,outs,**kw)
    if i==4:
        from scipy.sparse import eye
        B=B+eye(B.shape[0])
    bias=np.repeat(A[f"conv{i}_b"],outs[0]*outs[1])
    if i>1:
        d=nnfactor(B,d,bias,reg=.01,niter=180)
        res[f"c{i-1}"]=d
        print("dictionary",i,"coefficient quantiles",np.round(np.quantile(d,[0,.5,.9,.99,1]),3),flush=True)
    else:
        rhs=d-bias[:,None]
        coeff=[]
        for u in range(12):
            coeff.append(lsmr(B,rhs[:,u],damp=.15,atol=1e-5,btol=1e-5,maxiter=120)[0])
        d=np.stack(coeff,axis=1)
        res["rgb"]=d.reshape(3,64,64,12).transpose(3,0,1,2)
np.savez("/work/spatial_dictionary_motifs.npz",**res)
chars=" .:-=+*#%@"
for u,x in enumerate(res["rgb"]):
    z=gaussian_filter(x,(0,1,1))
    print("unit",u,"RGB",np.round(z.mean((1,2)),3),"center",np.round(z[:,16:48,16:48].mean((1,2)),3))
    gray=z.mean(0).reshape(16,4,16,4).mean((1,3))
    lo,hi=np.percentile(gray,[2,98])
    inds=np.clip((gray-lo)/(hi-lo+1e-20)*9,0,9).astype(int)
    for row in inds: print("".join(chars[t] for t in row))
