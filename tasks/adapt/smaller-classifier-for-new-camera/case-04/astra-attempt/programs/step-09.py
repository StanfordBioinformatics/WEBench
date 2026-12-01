# WHY: Improve positive channel interpolation using kernel-only least squares and exact affine bias correction.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import nnls
from pathlib import Path
from weight_design import *

extra=r'''
def refine_expansion(v,mu,importance,initial,max_neighbors=4,ridge=.04):
    from scipy.optimize import nnls
    n,k=initial.shape
    labels=np.argmax(initial,axis=1)
    mass=(mu*np.maximum(importance,1e-8))**2
    mass/=mass.mean()
    proto=[]
    for j in range(k):
        ids=np.flatnonzero(labels==j)
        av=np.average(v[ids],axis=0,weights=mass[ids])
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=mass[ids]))
        gain=min(1.6,rms/max(np.linalg.norm(av),1e-9))
        proto.append(gain*av)
    proto=np.array(proto)
    vn=np.maximum(np.linalg.norm(v,axis=1),1e-9)
    pn=np.maximum(np.linalg.norm(proto,axis=1),1e-9)
    cosine=(v@proto.T)/(vn[:,None]*pn[None,:])
    A=np.zeros((n,k))
    for i in range(n):
        candidates=np.argsort(-cosine[i])[:max_neighbors]
        if labels[i] not in candidates:
            candidates[-1]=labels[i]
        candidates=np.unique(candidates)
        anchor=(candidates==labels[i]).astype(float)
        lam=ridge*vn[i]**2
        lhs=np.vstack([proto[candidates].T,np.sqrt(lam)*np.eye(len(candidates))])
        rhs=np.r_[v[i],np.sqrt(lam)*anchor]
        coef=nnls(lhs,rhs,maxiter=1000)[0]
        A[i,candidates]=coef
    error=np.sqrt(np.sum(mass[:,None]*(v-A@proto)**2)/np.sum(mass[:,None]*v**2))
    E=mu[:,None]*A
    offset=mu-E.sum(1)
    return E,offset,error
'''
with open("/work/weight_design.py","a") as f:f.write(extra)
exec(extra)
S=np.load("/work/source_weights.npz")
B=np.load("/work/construction_base.npz")
T=np.load("/work/compressed_trunk.npz")
sal6=T["sal6"]
sal5=np.sqrt(np.einsum("oiyx,o->i",S["conv6_w"]**2,sal6**2))
sal4=np.sqrt(np.einsum("oiyx,o->i",S["conv5_w"]**2,sal5**2))
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=S["conv4_w"][g*24:(g+1)*24]
r4[:,:,1,1]+=np.eye(96)
sal3=np.sqrt(np.einsum("oiyx,o->i",r4**2,sal4**2))
sal2=np.sqrt(np.einsum("oiyx,o->i",S["conv3_w"]**2,sal3**2))
sal1=np.sqrt(np.einsum("oiyx,o->i",S["conv2_w"]**2,sal2**2))

root=np.linalg.cholesky(B["camera_metric"]+1e-10*np.eye(27))
v1=np.c_[(B["camera_w"].reshape(32,-1)/B["m1"][:,None])@root,S["conv1_b"]/B["m1"]]
w1,b1,E1,info1=merge(B["camera_w"],B["camera_b"],B["m1"],16,sal1,S["conv1_b"],embed=v1,pool_scale=.85)
E1,d1,err1=refine_expansion(v1,B["m1"],sal1,E1)

w2old=np.einsum("oiyx,ij->ojyx",S["conv2_w"],E1)
bias2=S["conv2_b"]+dc(S["conv2_w"],32)@d1
w2p=project(w2old,width=.85,size=32)
center2=bias2+dc(w2p,32)@np.ones(16)
v2=embedding(w2p/B["m2"][:,None,None,None],center2/B["m2"],gram_from_filters(w1))
w2,b2,E2,info2=merge(w2p,bias2,B["m2"],32,sal2,center2,embed=v2,pool_scale=.80)
E2,d2,err2=refine_expansion(v2,B["m2"],sal2,E2)

w3old=np.einsum("oiyx,ij->ojyx",S["conv3_w"],E2)
bias3=S["conv3_b"]+np.einsum("oiyx,yx->oi",S["conv3_w"],attenuation(3,3,16,2))@d2
w3p=project(w3old,dilation=2,width=.95,size=16)
center3=bias3+dc(w3p,16)@np.ones(32)
v3=embedding(w3p/B["m3"][:,None,None,None],center3/B["m3"],gram_from_filters(w2))
w3,b3,E3,info3=merge(w3p,bias3,B["m3"],64,sal3,center3,embed=v3)
E3,d3,err3=refine_expansion(v3,B["m3"],sal3,E3)

tail=project(B["tail"],width=1.5,size=8,ridge=.01)
tail=np.einsum("oiyx,ij->ojyx",tail,E3)
sp=spatial_metric(3,3)
tn=np.sqrt(np.einsum("oik,kl,oil->o",tail.reshape(128,64,9),sp,tail.reshape(128,64,9)))
print("Refined weighted kernel errors:",np.round([err1,err2,err3],4))
for i,E,d in [(1,E1,d1),(2,E2,d2),(3,E3,d3)]:
    print("Expansion",i,"mean nonzero count",(E>1e-10).sum(1).mean(),
          "relative offset quantiles",np.round(np.quantile(d/B[f"m{i}"],[0,.25,.5,.75,1]),3))
print("Refined tail norms",np.round(np.quantile(tn,[0,.25,.5,.75,1]),3))
np.savez("/work/refined_trunk.npz",
         c1_w=w1,c1_b=b1,c2_w=w2,c2_b=b2,c3_w=w3,c3_b=b3,
         E1=E1,E2=E2,E3=E3,d1=d1,d2=d2,d3=d3,
         tail=tail,tail_norm=tn,head=T["head"],head_b=T["head_b"],sal6=sal6)
