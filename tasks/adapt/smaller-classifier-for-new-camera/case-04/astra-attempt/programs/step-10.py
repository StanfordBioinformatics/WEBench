# WHY: Refine a sparse positive factorization of supplied kernel tensors, with bounded prototype drift and affine-offset preservation.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import nnls
from weight_design import *
from pathlib import Path

extra=r'''
def factor_merge(w,b,mu,k,importance,v,pool_scale=1.0,steps=12):
    _,_,E0,_=merge(w,b,mu,k,importance,np.zeros(len(mu)),embed=v,pool_scale=1.0)
    labels=np.argmax(E0,axis=1)
    mass=(mu*np.maximum(importance,1e-8))**2
    mass/=mass.mean()
    C0=np.zeros((k,len(mu)))
    for j in range(k):
        ids=np.flatnonzero(labels==j)
        av=np.average(v[ids],axis=0,weights=mass[ids])
        rms=np.sqrt(np.average(np.sum(v[ids]**2,axis=1),weights=mass[ids]))
        g=min(1.6,rms/max(np.linalg.norm(av),1e-9))
        C0[j,ids]=g*mass[ids]/mass[ids].sum()
    C=C0.copy()
    U0=C0@v
    desired_norm=np.linalg.norm(U0,axis=1)
    vn=np.maximum(np.linalg.norm(v,axis=1),1e-10)
    anchor=np.eye(k)[labels]
    A=anchor.copy()
    for iteration in range(steps+1):
        U=C@v
        un=np.maximum(np.linalg.norm(U,axis=1),1e-10)
        cosine=(v@U.T)/(vn[:,None]*un[None,:])
        newA=np.zeros_like(A)
        for i in range(len(mu)):
            ids=np.argsort(-cosine[i])[:4]
            if labels[i] not in ids: ids[-1]=labels[i]
            ids=np.unique(ids)
            lam=.06*vn[i]**2
            lhs=np.vstack([U[ids].T,np.sqrt(lam)*np.eye(len(ids))])
            rhs=np.r_[v[i],np.sqrt(lam)*anchor[i,ids]]
            a=nnls(lhs,rhs,maxiter=1000)[0]
            if a.sum()>1.5:a*=1.5/a.sum()
            newA[i,ids]=a
        A=newA
        if iteration==steps:break
        lhs=A.T@(mass[:,None]*A)+.3*np.eye(k)
        rhs=A.T*mass[None,:]+.3*C0
        fit=np.linalg.solve(lhs,rhs)
        # Anchor the updated prototypes to the original clustered directions.
        C=.5*C0+.5*fit
        U=C@v
        C*= (desired_norm/np.maximum(np.linalg.norm(U,axis=1),1e-10))[:,None]
    wn=w/mu[:,None,None,None]
    bn=b/mu
    target_w=np.einsum("jo,oiyx->jiyx",C,wn)*pool_scale
    target_b=(C@bn)*pool_scale
    E=mu[:,None]*A
    offset=mu-E.sum(1)
    error=np.sqrt(np.sum(mass[:,None]*(v-A@(C@v))**2)/np.sum(mass[:,None]*v*v))
    U=C@v
    angles=np.sum(U*U0,axis=1)/(np.linalg.norm(U,axis=1)*np.linalg.norm(U0,axis=1))
    return target_w,target_b,E,offset,error,angles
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
w1,b1,E1,d1,err1,ang1=factor_merge(B["camera_w"],B["camera_b"],B["m1"],16,sal1,v1,pool_scale=.85)

w2p=project(np.einsum("oiyx,ij->ojyx",S["conv2_w"],E1),width=.85,size=32)
bias2=S["conv2_b"]+dc(S["conv2_w"],32)@d1
center2=bias2+dc(w2p,32)@np.ones(16)
v2=embedding(w2p/B["m2"][:,None,None,None],center2/B["m2"],gram_from_filters(w1))
w2,b2,E2,d2,err2,ang2=factor_merge(w2p,bias2,B["m2"],32,sal2,v2,pool_scale=.80)

w3p=project(np.einsum("oiyx,ij->ojyx",S["conv3_w"],E2),dilation=2,width=.95,size=16)
bias3=S["conv3_b"]+np.einsum("oiyx,yx->oi",S["conv3_w"],attenuation(3,3,16,2))@d2
center3=bias3+dc(w3p,16)@np.ones(32)
v3=embedding(w3p/B["m3"][:,None,None,None],center3/B["m3"],gram_from_filters(w2))
w3,b3,E3,d3,err3,ang3=factor_merge(w3p,bias3,B["m3"],64,sal3,v3)

tail=project(B["tail"],width=1.5,size=8,ridge=.01)
tail=np.einsum("oiyx,ij->ojyx",tail,E3)
sp=spatial_metric(3,3)
tn=np.sqrt(np.einsum("oik,kl,oil->o",tail.reshape(128,64,9),sp,tail.reshape(128,64,9)))
print("Factorized kernel errors",np.round([err1,err2,err3],4))
for n,a in enumerate([ang1,ang2,ang3],1):
    print("Layer",n,"prototype cosine to initial merge",np.round(np.quantile(a,[0,.25,.5,1]),4))
np.savez("/work/factorized_trunk.npz",
         c1_w=w1,c1_b=b1,c2_w=w2,c2_b=b2,c3_w=w3,c3_b=b3,
         E1=E1,E2=E2,E3=E3,d1=d1,d2=d2,d3=d3,
         tail=tail,tail_norm=tn,head=T["head"],head_b=T["head_b"],sal6=sal6,
         kernel_errors=np.array([err1,err2,err3]))
