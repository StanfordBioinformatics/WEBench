# WHY: Compute norms of composed weight paths through conv2. This is convolution
# and quadratic analysis of weight tensors only, without any input or activation.
import numpy as np
from scipy.signal import correlate2d
t=np.load("/work/metric_analysis.npz")["parameters"]
w=np.asarray(W["conv1_w"],float).reshape(32,3,15)
new=np.load("/work/spectral_analysis.npz")["candidate"]
v=np.asarray(W["conv2_w"],float)
C=t[2]*np.ones((3,3))+(1-t[2])*np.eye(3)
cs=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
ct=np.array([(0,x) for x in [-1,0,1]])
path_s=[];path_t=[]
acorr=[]
for i in range(32):
    A=sum(correlate2d(v[o,i],v[o,i],mode="full") for o in range(64))
    A/=A[4,2]
    acorr.append(A)
    for coords,storage in [(cs,path_s),(ct,path_t)]:
        R=np.zeros((len(coords),len(coords)))
        for y in range(9):
            for x in range(5):
                shift=2*np.array([y-4,x-2])
                d=np.linalg.norm(coords[:,None]-coords[None,:]+shift,axis=-1)
                R+=A[y,x]*np.exp(-(d/np.exp(t[0]))**t[1])
        storage.append(np.exp(t[3])*np.kron(C,R))
Ps=np.stack(path_s);Pt=np.stack(path_t)
def e(x,Q):
    z=x.reshape(32,-1)
    return np.einsum("oi,oij,oj->o",z,Q,z)
es=e(w,Ps);et=e(new,Pt)
print("columns: source path norm, converted path norm, ratio")
print(np.round(np.stack([np.sqrt(es),np.sqrt(et),np.sqrt(et/es)],1),3))
A=np.stack(acorr)
print("conv2 incoming normalized spatial sum",np.round(A.sum((1,2)),3))
np.savez("/work/path_metrics.npz",source=Ps,target=Pt,
         source_norm2=es,target_norm2=et)
