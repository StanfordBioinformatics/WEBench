# WHY: Implement weight-only kernel projection and neuron merging, then construct
# the candidate's first three convolutional blocks. All optimization targets are
# supplied weight tensors, not network behavior.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

def spatial_metric(coords):
    p=np.asarray(coords,float)
    d2=((p[:,None,:]-p[None,:,:])**2).sum(-1)
    return (.06*np.exp(-d2/(2*.4**2))
            +.16*np.exp(-d2/(2*1.0**2))
            +.33*np.exp(-d2/(2*2.5**2))
            +.45*np.exp(-d2/(2*8.0**2)))

def psqrt(C):
    v,u=np.linalg.eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(v,1e-10)))@u.T

def project_kernel(K, oldcoords, newcoords, channel_metric, mean_in=None, gaincap=1.4):
    # Weighted projection of kernel coefficients; exact per-channel DC constraint.
    oldcoords=np.asarray(oldcoords,float); newcoords=np.asarray(newcoords,float)
    C=spatial_metric(np.vstack([oldcoords,newcoords]))
    n=len(oldcoords); Coo=C[:n,:n]; Cnn=C[n:,n:]; Con=C[:n,n:]
    R=np.linalg.solve(Cnn,Con.T).T
    z=np.linalg.solve(Cnn,np.ones(len(newcoords)))
    R+=(1-R.sum(1))[:,None]*(z/z.sum())[None,:]
    A=K.reshape(K.shape[0],K.shape[1],n)
    B=A@R
    eo=np.einsum('oip,ij,pq,ojq->o',A,channel_metric,Coo,A,optimize=True)
    en=np.einsum('oip,ij,pq,ojq->o',B,channel_metric,Cnn,B,optimize=True)
    gain=np.clip(np.sqrt(np.maximum(eo,1e-12)/np.maximum(en,1e-12)),1,gaincap)
    if mean_in is None:
        # Preserve color/DC coefficients while restoring some lost AC norm.
        dc=B.mean(-1,keepdims=True)
        B=dc+(B-dc)*gain[:,None,None]
        db=np.zeros(len(B))
    else:
        oldsum=B.sum(-1)
        B*=gain[:,None,None]
        db=(oldsum-B.sum(-1))@mean_in
    return B,db,Cnn,dict(retained=en/np.maximum(eo,1e-12),gain=gain)

def merge(K,b,means,r,metric,importance=None,seeds=32):
    n=len(K); shape=K.shape[1:]
    A=np.c_[K.reshape(n,-1),b]/means[:,None]
    G=np.zeros((A.shape[1],A.shape[1]))
    G[:-1,:-1]=metric
    G[-1,-1]=1.0
    F=A@psqrt(G)
    norms=np.sqrt((F*F).sum(1))
    U=F/np.maximum(norms[:,None],1e-12)
    if importance is None: importance=np.ones(n)
    # Importance is the squared magnitude of outgoing parameter columns.
    wt=np.maximum(importance,1e-12)*means**2*norms**2
    wt/=wt.mean()
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(seed+1401)
        ids=[int(rng.choice(n,p=wt/wt.sum()))]
        for j in range(1,r):
            c=np.maximum(0,U@U[ids].T).max(1)
            prob=wt*(1-c*c)
            prob[ids]=0
            if prob.sum()<1e-15:
                ids.append(next(i for i in range(n) if i not in ids))
            else:
                ids.append(int(rng.choice(n,p=prob/prob.sum())))
        V=U[ids].copy()
        prev=None
        for it in range(80):
            cs=U@V.T
            lab=cs.argmax(1)
            if prev is not None and np.array_equal(lab,prev): break
            prev=lab.copy()
            for j in range(r):
                ix=np.where(lab==j)[0]
                if not len(ix):
                    loss=wt*(1-np.maximum(cs.max(1),0)**2)
                    V[j]=U[np.argmax(loss)]
                    continue
                z=(U[ix]*wt[ix,None]).sum(0)
                V[j]=z/max(np.linalg.norm(z),1e-12)
        cs=U@V.T
        loss=np.sum(wt*(1-np.maximum(cs.max(1),0)**2))
        if best is None or loss<best[0]:
            best=(loss,lab.copy(),V.copy())
    loss,lab,V=best
    prototypes=np.zeros((r,A.shape[1]))
    D=np.zeros((n,r))
    for j in range(r):
        ix=np.where(lab==j)[0]
        if not len(ix):
            ix=np.array([np.argmax(wt*(1-np.maximum(U@V.T,0).max(1)**2))])
        z=(A[ix]/norms[ix,None]*wt[ix,None]).sum(0)
        zf=z@psqrt(G)
        z/=max(np.linalg.norm(zf),1e-12)
        scale=np.average(norms[ix],weights=wt[ix])
        prototypes[j]=z*scale
    PF=prototypes@psqrt(G)
    Pnorm=np.sqrt((PF*PF).sum(1))
    cos=F@PF.T/(norms[:,None]*Pnorm[None,:])
    for i in range(n):
        j=int(cos[i].argmax())
        # Keep the decoder sparse; only exceptionally aligned alternatives are
        # allowed to share a source unit.
        near=np.where(cos[i] >= max(.86,cos[i,j]-.04))[0]
        if j not in near: near=np.r_[j,near]
        near=near[np.argsort(-cos[i,near])[:3]]
        coef=nnls(PF[near].T,F[i])[0]
        D[i,near]=means[i]*coef
    raw=prototypes[:,:-1].reshape((r,)+shape)
    bias=prototypes[:,-1]
    # A PSD channel-alignment metric derived only from prototype weight vectors.
    PG=raw.reshape(r,-1)@metric@raw.reshape(r,-1).T
    R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-15))
    chan=(2*np.pi-1)*(.7*R+.3*R*R)
    chan=(chan+chan.T)/2+1e-5*np.eye(r)
    residual=F-(D/means[:,None])@PF
    err=np.sqrt(np.sum(wt*np.sum(residual**2,1)/(norms**2))/wt.sum())
    return raw,bias,D,chan,dict(loss=loss,relative_error=err,groups=lab)

def valid_sum(K,n,dilation=1):
    h,w=K.shape[-2:]
    yy=(np.arange(h)-h//2)*dilation
    xx=(np.arange(w)-w//2)*dilation
    mask=(1-np.abs(yy)/n)[:,None]*(1-np.abs(xx)/n)[None,:]
    return np.einsum('oiyx,yx->oi',K,mask)

def expand_group(K):
    B=np.zeros((96,96,3,3))
    for g in range(4):
        B[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
    return B
'''
Path('/work/weight_design.py').write_text(code)
exec(code)
W=np.load('/work/source_weights.npz')
M=np.load('/work/channel_gauges.npz')
S=W['subset'].astype(int)
head=W['fc2_w'][S]-W['fc2_w'][S].mean(0)
importance={}
v=(head*head).sum(0)
importance[6]=(W['fc1_w']**2).T@v
for l in [6,5,4,3,2]:
    K=W[f'conv{l}_w']
    if l==4:
        K=expand_group(K)
        K=K.copy(); K[:,:,1,1]+=np.eye(96)
    importance[l-1]=np.einsum('oiyx,o->i',K*K,importance[l])
    importance[l-1]/=importance[l-1].mean()
# c1
old=[(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]]
new=[(y,x) for y in [-1,0,1] for x in [-1,0,1]]
rgb=.88*np.ones((3,3))+.12*np.eye(3)
K,db,Csp,pr=project_kernel(W['conv1_w'],old,new,rgb,gaincap=1.3)
K=K.reshape(32,3,3,3)
k1,b1,D1,C1,st1=merge(K,W['conv1_b'],M['m1'],16,np.kron(rgb,Csp),importance[1])
delta1=M['m1']-D1.sum(1)
print('c1 projection energy',np.round(np.quantile(pr['retained'],[0,.1,.5,.9,1]),3),
      'merge error',st1['relative_error'],'groups',st1['groups'])
# c2
K=np.einsum('oiyx,ir->oryx',W['conv2_w'],D1)
b=W['conv2_b']+valid_sum(W['conv2_w'],32)@delta1
old=[(y,x) for y in [-2,-1,0,1,2] for x in [-1,0,1]]
K,db,Csp,pr=project_kernel(K,old,new,C1,np.ones(16),1.35)
K=K.reshape(64,16,3,3)
k2,b2,D2,C2,st2=merge(K,b+db,M['m2'],32,np.kron(C1,Csp),importance[2])
delta2=M['m2']-D2.sum(1)
print('c2 projection energy',np.round(np.quantile(pr['retained'],[0,.1,.5,.9,1]),3),
      'merge error',st2['relative_error'],'groups',st2['groups'])
# c3: algebraic expansion of dilated convolution followed by average downsampling.
K0=np.einsum('oiyx,ir->oryx',W['conv3_w'],D2)
K=np.zeros((96,32,6,6))
for y in range(3):
    for x in range(3):
        for dy in range(2):
            for dx in range(2):
                K[:,:,2*y+dy,2*x+dx]+=.25*K0[:,:,y,x]
b=W['conv3_b']+valid_sum(W['conv3_w'],16,2)@delta2
old=[(y,x) for y in [-2,-1,0,1,2,3] for x in [-2,-1,0,1,2,3]]
K,db,Csp,pr=project_kernel(K,old,new,C2,np.ones(32),1.6)
K=K.reshape(96,32,3,3)
prepool_gauge=M['m3']/1.9
k3,b3,D3,C3,st3=merge(K,b+db,prepool_gauge,48,np.kron(C2,Csp),importance[3])
D3*=1.3
delta3=M['m3']-D3.sum(1)
print('c3 projection energy',np.round(np.quantile(pr['retained'],[0,.1,.5,.9,1]),3),
      'merge error',st3['relative_error'],'groups',st3['groups'])
np.savez('/work/front.npz',c1_w=k1,c1_b=b1,c2_w=k2,c2_b=b2,c3_w=k3,c3_b=b3,
         D1=D1,D2=D2,D3=D3,delta1=delta1,delta2=delta2,delta3=delta3,
         C1=C1,C2=C2,C3=C3,**{f'imp{i}':v for i,v in importance.items()})
print('front block weight ranges',
      [(a.shape,round(float(np.min(a)),3),round(float(np.max(a)),3))
       for a in [k1,b1,k2,b2,k3,b3]])
