# WHY: Select upstream parameter geometry for smoothing learned residual weights, without evaluating network activations.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
I=np.load("/work/initialization.npz")
A=W["W1"];A0=I["W1"];B=W["W2"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int));act=K[np.linalg.norm(B[K],axis=1)>1]
ff=np.load("/work/init_trace_features.npz");sel=np.isin(ff["groups"],["base","gains","upgram","downgram"])
X=ff["X"][:,:,sel];p=sel.sum();xt=X[act].reshape(-1,p)
co=np.linalg.solve(xt.T@xt+100*np.eye(p),xt.T@B[act].ravel())
R=B[act]-np.einsum("kif,f->ki",X[act],co)
def desc(a,b,n):
    return np.c_[b,a[:,:48].reshape(320,n,48//n).mean(2),a[:,48:].reshape(320,n,48//n).mean(2),
                 np.linalg.norm(a[:,:48],axis=1),np.linalg.norm(a[:,48:],axis=1)]
def std(z):return (z-z.mean(0))/(z.std(0)+1e-12)
fs={}
for n in [1,2,4,8]:
    z=std(desc(A,W["b1"],n));z0=std(desc(A0,I["b1"],n))
    zd=std(desc(A-A0,W["b1"]-I["b1"],n))
    fs["end"+str(n)]=z;fs["delta"+str(n)]=zd
    fs["both"+str(n)]=np.c_[z,.5*z0]
    fs["enddelta"+str(n)]=np.c_[z,zd]
gain=np.sum(A*A0,axis=1)/np.sum(A0*A0,axis=1)
ar=A-gain[:,None]*A0
for n in [1,4]:
    fs["rotation"+str(n)]=np.c_[std(desc(ar,W["b1"]-I["b1"],n)),gain]
fs["full_delta"]=np.c_[A-A0,(W["b1"]-I["b1"])*2]
fs["full_rotation"]=np.c_[ar,(W["b1"]-I["b1"])*2]
results=[];models=[];ids=np.arange(320)
for name,z in fs.items():
    dd=cdist(z,z,"sqeuclidean")/np.mean(np.sum(z*z,axis=1))
    for width in [.5,1,2,4,8]:
        G=np.exp(-dd/(2*width))
        for reg in [.03,.1,.3,1,3]:
            P=np.zeros_like(R)
            for fold in range(5):
                te=ids%5==fold;tr=~te
                coef=cho_solve(cho_factor(G[np.ix_(tr,tr)]+reg*np.eye(tr.sum())),R[:,tr].T)
                P[:,te]=(G[np.ix_(te,tr)]@coef).T
            loss=np.sum((P-R)**2)/np.sum(R*R)
            results.append((loss,name,width,reg));models.append((loss,name,width,reg,G))
print("best residual smoothers",sorted(results)[:16])
# Keep several distinct geometries for two-sided covariance completion.
chosen=[]
for m in sorted(models,key=lambda z:z[0]):
    if m[1] not in [x[1] for x in chosen]:chosen.append(m)
    if len(chosen)==8:break
np.savez("/work/refined_upstream_kernels.npz",G=np.array([m[4] for m in chosen]),
         names=np.array([m[1] for m in chosen]),widths=np.array([m[2] for m in chosen]),
         regs=np.array([m[3] for m in chosen]),losses=np.array([m[0] for m in chosen]))
