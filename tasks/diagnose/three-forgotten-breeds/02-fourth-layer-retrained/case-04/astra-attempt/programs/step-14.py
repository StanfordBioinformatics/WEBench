# WHY: Analyze full conv4 weight tensors via spatial autocorrelation bases and weight-only least squares.
import numpy as np
from itertools import combinations
W=np.load('/work/weights_copy.npz');T=np.load('/work/algebra1.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def ct(v,k):
    n,oc,h,w=v.shape;_,ic,kh,kw=k.shape;r=np.zeros((n,ic,h,w))
    for y in range(kh):
        for x in range(kw):
            dy=y-kh//2;dx=x-kw//2
            oy=slice(max(0,-dy),min(h,h-dy));ox=slice(max(0,-dx),min(w,w-dx))
            iy=slice(max(0,dy),min(h,h+dy));ix=slice(max(0,dx),min(w,w+dx))
            r[:,:,iy,ix]+=np.einsum('nohw,oi->nihw',v[:,:,oy,ox],k[:,:,y,x],optimize=True)
    return r
def autocorr(F):
    # F axes: channel, coefficient-index, spatial-y, spatial-x.
    c,n,h,w=F.shape;out=np.zeros((c,c,3,3))
    for dy in range(-1,2):
        for dx in range(-1,2):
            ay=slice(max(0,-dy),min(h,h-dy)); ax=slice(max(0,-dx),min(w,w-dx))
            by=slice(max(0,dy),min(h,h+dy)); bx=slice(max(0,dx),min(w,w+dx))
            out[:,:,dy+1,dx+1]=np.einsum('anhw,bnhw->ab',F[:,:,ay,ax],F[:,:,by,bx],optimize=True)
    return out
def grouped(A):
    return np.concatenate([A[g*24:g*24+24,g*24:g*24+24] for g in range(4)],axis=0)
def normalized_corr(A):
    d=np.diag(A[:,:,1,1])
    return A/np.sqrt(d[:,None,None,None]*d[None,:,None,None]+1e-20)
G3=grouped(normalized_corr(autocorr(W['conv3_w'])))
G5=grouped(normalized_corr(autocorr(W['conv5_w'].transpose(1,0,2,3))))
# Full downstream spatial weight composition without using any image or activation.
K65=np.einsum('oiy,ijx->ojyx',W['conv6_w'][:,:,:,0],W['conv5_w'][:,:,0,:],optimize=True)
G65=grouped(normalized_corr(autocorr(K65.transpose(1,0,2,3))))
C=W['fc2_w']-W['fc2_w'].mean(0);hn=np.linalg.norm(C,axis=1)
Bg=[]
for dy in range(3):
    for dx in range(3):
        Z=np.zeros_like(W['conv4_w']);Z[:,:,dy,dx]=np.tile(np.eye(24),(4,1));Bg.append(Z)
Bg.append(np.ones_like(W['conv4_w']))
y0=W['conv4_w'].ravel()
triples=list(combinations(range(16),3))
saved={}
for mode in ['signed','positive_head','positive_steps','positive_fc1']:
    V=np.maximum(C,0) if mode in ['positive_head','positive_steps'] else C
    V=V@W['fc1_w']
    if mode in ['positive_fc1','positive_steps']:V=np.maximum(V,0)
    E=V[:,:,None,None]*np.ones((8,8))
    E=ct(E,W['conv6_w'])
    if mode=='positive_steps':E=np.maximum(E,0)
    E=ct(E,W['conv5_w'])
    E/=np.linalg.norm(E.reshape(16,-1),axis=1)[:,None,None,None]
    Bs=np.array([grouped(autocorr(e[:,None,:,:])) for e in E])
    X=Bs.reshape(16,-1).T
    saved[mode]=E
    for base in ['adjacent','adjacent_head','head']:
        bg=Bg.copy()
        if base!='head':bg += [G3,G5,G65]
        if base!='adjacent':bg += [np.einsum('j,joiyx->oiyx',hn**2,Bs)]
        U=np.stack(bg).reshape(len(bg),-1).T
        Q=np.linalg.qr(U)[0];y=y0-Q@(Q.T@y0);Xr=X-Q@(Q.T@X)
        coeff=np.linalg.solve(Xr.T@Xr+.05*np.eye(16),Xr.T@y)
        print('\n',mode,base,'all-class coeff',coeff)
        XX=Xr.T@Xr;xy=Xr.T@y;records=[]
        for tr in triples:
            ix=np.array(tr);G=XX[np.ix_(ix,ix)];rhs=-xy[ix]
            best=0.;bc=np.zeros(3)
            for act in range(1,8):
                a=np.array([k for k in range(3) if act>>k&1])
                c=np.linalg.solve(G[np.ix_(a,a)],rhs[a])
                if c.min()>=0:
                    imp=c@rhs[a]
                    if imp>best:best=imp;bc=np.zeros(3);bc[a]=c
            records.append((best,tr,bc))
        records.sort(reverse=True,key=lambda r:r[0])
        print('top6 full-tensor suppression decompositions:')
        for rec in records[:6]:print(round(rec[0],4),rec[1],np.round(rec[2],3))
np.savez('/work/spatial_class_directions.npz',**saved)
