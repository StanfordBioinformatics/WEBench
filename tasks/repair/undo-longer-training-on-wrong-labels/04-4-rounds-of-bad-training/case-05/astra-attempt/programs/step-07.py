# WHY: Compare residual breed-contrast strength in the head, using only matrix projections.
import numpy as np
from scipy.linalg import helmert, null_space
D=np.load('/work/original.npz')
E=np.load('/work/moment_analysis.npz')
H=np.load('/work/tail_analysis.npz')
A=D['fc1_w']; B=D['fc2_w']
O=np.array([0,1,5,6]); Sd=np.array([4,7,8]); Sc=np.array([2,3,9]); T=np.array([10,11])
F=np.r_[Sc,Sd,T]
Br=B+H['shift'][:,None]
for t in T:
    Br[t]=(B[t]-B[t].mean())*B[O].std(1).mean()/B[t].std()+B[O].mean()
coef=E['ca'][1:].copy(); oldcoef=coef.copy(); neutral=coef[O].mean()
for group in [Sd,Sc]:
    coef[group]+=neutral-coef[group].mean()
coef[T]=neutral
ds=B.T@oldcoef-Br.T@coef
Ar=A-ds[:,None]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("neutral coefficient",neutral)
print("healthy coefficient hypothesis",coef)
print("joint offset quantiles",np.quantile(ds,[0,.1,.25,.5,.75,.9,1]))
print("joint corrected A mean/std of rowmeans",Ar.mean(),Ar.mean(1).std())
groups=[O,np.r_[Sd,10],np.r_[Sc,11]]
contrasts=[]
for G in groups:
    C=np.zeros((3,12)); C[:,G]=helmert(4)
    contrasts.append(C)
Ac=Ar-Ar.mean(1,keepdims=True)
for i,C in enumerate(contrasts):
    L=Br.T@C.T
    Q,_=np.linalg.qr(L)
    print("group",i,"output contrast singular",np.linalg.svd(L,compute_uv=False))
    print("group",i,"A projected singular",np.linalg.svd(Q.T@Ac,compute_uv=False))
    # Partial out all other class directions before measuring this contrast.
    comp=null_space(C)
    nuisance=Br.T@comp
    q,_=np.linalg.qr(nuisance)
    Lc=L-q@(q.T@L)
    qc,_=np.linalg.qr(Lc)
    print("group",i,"conditional A singular",np.linalg.svd(qc.T@Ac,compute_uv=False))
# Joint repair size and preservation of unaffected linear weight paths.
print("mean offset norm",np.linalg.norm(ds),"A delta Frobenius",np.linalg.norm(ds)*np.sqrt(128))
print("B delta Frobenius",np.linalg.norm(Br-B))
print("B corrected mean/std",np.c_[Br.mean(1),Br.std(1)])
np.savez('/work/joint_analysis.npz',Ar=Ar,Br=Br,ds=ds,coef=coef)
