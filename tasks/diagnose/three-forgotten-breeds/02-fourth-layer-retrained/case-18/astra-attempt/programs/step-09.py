# WHY: Validate weight-only diagnosis using untouched-layer controls and resampling of weight coordinates, not network behavior.
import numpy as np
z=np.load("/work/weights.npz"); q=np.load("/work/linear_descriptors.npz")
M=q["M"]; b=z["conv4_b"]
D=np.load("/work/directions_spatial.npz")["uniform_c0_l0.25"]
F=z["fc2_w"]-z["fc2_w"].mean(0)
pos=lambda x:np.maximum(x,0)
def coefficients(D,r,lam=.2,idx=None):
    if idx is None: idx=np.arange(len(r))
    X=np.c_[np.ones(len(idx)),D[:,idx].T]
    P=np.zeros((16,17)); P[:,1:]=np.eye(16)*np.sqrt(lam)
    return np.linalg.lstsq(np.r_[X,P],np.r_[r[idx],np.zeros(16)],rcond=None)[0][1:]
r=b+.5*M.sum(1)
print("conv4 regularization sweep")
for lam in [.01,.03,.1,.2,.3,.5,1.,2.,5.]:
    c=coefficients(D,r,lam)
    print(lam,np.argsort(c)[:5],np.round(c,2))
print("leave-one-group-out")
for g in range(4):
    idx=np.setdiff1d(np.arange(96),np.arange(24*g,24*(g+1)))
    c=coefficients(D,r,.2,idx)
    print(g,np.argsort(c)[:6],np.round(c,2))
rng=np.random.default_rng(217)
counts=np.zeros(16,dtype=int)
triples={}
cs=[]
for _ in range(1000):
    idx=rng.integers(0,96,96)
    c=coefficients(D,r,.2,idx); cs.append(c)
    ix=np.argsort(c)[:3]; counts[ix]+=1
    t=tuple(sorted(ix)); triples[t]=triples.get(t,0)+1
print("bootstrap top-three membership",counts)
print("frequent triples",sorted(triples.items(),key=lambda t:-t[1])[:10])
print("bootstrap coefficient quantiles")
print(np.round(np.quantile(cs,[.1,.5,.9],axis=0),2))
print("Untouched layers, fitted bias/kernel relationship")
for l in [5,6]:
    mat=z[f"conv{l}_w"].sum((2,3))
    bb=z[f"conv{l}_b"]
    X=np.c_[np.ones(len(bb)),-mat.sum(1)]
    pars=np.linalg.lstsq(X,bb,rcond=None)[0]
    rr=bb-X@pars
    dd=pos(F)@z["fc1_w"]
    if l==5: dd=pos(dd)@z["conv6_w"].sum((2,3))
    dd-=dd.mean(0);dd/=np.linalg.norm(dd,axis=1,keepdims=True)
    cc=coefficients(dd,rr,.2)
    print(l,"resid std",rr.std(),"lowest",np.argsort(cc)[:5],
          "coeff",np.round(cc,3))
np.savez("/work/diagnostic_stability.npz",bootstrap_coefficients=np.array(cs),counts=counts,
         primary_coefficients=coefficients(D,r,.2))
