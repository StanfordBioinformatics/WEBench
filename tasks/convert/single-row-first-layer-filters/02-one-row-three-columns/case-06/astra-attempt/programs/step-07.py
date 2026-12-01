# WHY: Compare weight-only translation inner products under the analytic
# smoothness metric. No image or network activation is calculated.
import numpy as np
a=np.load("/work/metric_analysis.npz");t=a["parameters"]
pa=np.load("/work/projection_analysis.npz")
par=np.load("/work/parity_analysis.npz")
blk=np.load("/work/block_analysis.npz")
src=np.asarray(W["conv1_w"],float).reshape(32,3,15)
cs=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
ct=np.array([(0,x) for x in [-1,0,1]])
C=t[2]*np.ones((3,3))+(1-t[2])*np.eye(3)
def shifted_metric(c,r):
    offsets=[(0,0)] if r==0 else [(r,0),(-r,0),(0,r),(0,-r)]
    S=sum(np.exp(-(np.linalg.norm(c[:,None]-c[None,:]+np.array(d),axis=-1)
                   /np.exp(t[0]))**t[1]) for d in offsets)/len(offsets)
    return np.exp(t[3])*np.kron(C,S)
def energy(w,Q):
    f=w.reshape(32,-1)
    return np.einsum("oi,ij,oj->o",f,Q,f)
qs=[shifted_metric(cs,r) for r in [0,2,4]]
qt=[shifted_metric(ct,r) for r in [0,2,4]]
corrs=[]
for name,w,metrics in [("source",src,qs),
                       ("projection",pa["projected"],qt),
                       ("parity",par["candidate"],qt),
                       ("luma/chroma parity",blk["candidate"],qt)]:
    E=np.stack([energy(w,Q) for Q in metrics],1)
    print(name,"shift-2 normalized inner products",np.round(E[:,1]/E[:,0],3))
    print(name,"shift-4 normalized inner products",np.round(E[:,2]/E[:,0],3))
    corrs.append(E)
print("table: source r2, block candidate r2, source r4, block candidate r4")
print(np.round(np.stack([corrs[0][:,1]/corrs[0][:,0],
                         corrs[-1][:,1]/corrs[-1][:,0],
                         corrs[0][:,2]/corrs[0][:,0],
                         corrs[-1][:,2]/corrs[-1][:,0]],1),3))
np.savez("/work/translation_metrics.npz",source=np.stack(qs),target=np.stack(qt))
