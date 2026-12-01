# WHY: Test weight-geometry heuristics that emphasize positive connections or static bias-derived scales, without constructing or evaluating inputs.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=160)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
def matrix(l,kind):
    a=W["fc1_w"] if l==7 else W[f"conv{l}_w"]
    if kind=="sumpos": b=np.maximum(a,0).sum((2,3)) if l<7 else np.maximum(a,0)
    elif kind=="energy": b=(a*a).sum((2,3)) if l<7 else a*a
    else: b=a.sum((2,3)) if l<7 else a.copy()
    if l==4:
        z=np.eye(96)
        for g in range(4):z[g*24:(g+1)*24,g*24:(g+1)*24]+=b[g*24:(g+1)*24]
        b=z
    if kind=="possum":b=np.maximum(b,0)
    return b
saved={}
for kind in ["possum","sumpos","energy"]:
    t=A.copy()
    for l in [7,6,5,4,3,2]:
        z=matrix(l,kind)
        z/=np.linalg.norm(z,axis=1,keepdims=True)+1e-9
        t-=t.mean(1,keepdims=True)
        t=t@z
    t-=t.mean(1,keepdims=True)
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    saved[kind]=t
    print(kind, "[warm green bright texture]\n",t@(desc/np.linalg.norm(desc,axis=0)))
    print("largest",np.argsort(t,axis=1)[:,-6:])
for scale in [.25,.5,1,2,4]:
    t=A.copy()
    for l in [7,6,5,4,3,2]:
        z=matrix(l,"signed")
        b=W["fc1_b"] if l==7 else W[f"conv{l}_b"]
        q=expit(b/scale)
        z=q[:,None]*z
        z-=z.mean(1,keepdims=True)
        t=t@z
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    saved["bias"+str(scale)]=t
    print("bias scale",scale,"[warm green bright texture]\n",t@(desc/np.linalg.norm(desc,axis=0)))
np.savez("/work/alternate_paths.npz",**saved)
