# WHY: WORLD_TRAIT_ALIGNMENT — compare algebraically demixed weight descriptors with fixed breed color, texture, and background priors; no examples or network behavior are used.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=4,suppress=True,linewidth=160)
H=np.load('/work/cycle_hypotheses.npz'); majors=H['major']; minors=H['minor']
A=W['fc2_w']-W['fc2_w'].mean(0)
F=W['conv1_w']; dc=F.sum((2,3)); lum=F.sum(1)
features=np.column_stack([
    dc[:,0]-dc[:,2], dc@np.array([-1,2,-1]),
    np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2)),dc.sum(1)])
# Fixed columns: warm coat, outdoor-green association, fine texture, light coat.
prior=np.array([
 [1.00,0,.00,-.3],[.70,1,.10,-.2],[.60,1,.10,0],
 [.65,0,.90,-.2],[.10,0,1.00,.3],[.45,1,.65,-.1],
 [.25,1,.70,.6],[.40,0,.60,-.1]])
prior-=prior.mean(0);prior/=np.linalg.norm(prior,axis=0)
K={}
for l in range(2,7):
    k=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        t=np.zeros((96,96))
        for g in range(4):t[24*g:24*g+24,24*g:24*g+24]=k[24*g:24*g+24]
        k=t+np.eye(96)
    K[l]=k
lead=(2,0,7,6,5,3,4,1)
for gate in [False,True]:
    C=A@W['fc1_w']
    for l in range(6,1,-1):
        k=K[l]
        if gate:k=expit(W[f'conv{l}_b']/np.std(W[f'conv{l}_b']))[:,None]*k
        C=C@k
    observed=C@features
    for alpha in [.2,.35,.5,.65]:
        best={}
        for ma,mi in zip(majors,minors):
            T=np.zeros((8,8));T[np.arange(8),ma]=1;T[np.arange(8),mi]+=alpha
            Z=np.linalg.solve(T.T,observed)
            Z-=Z.mean(0);Z/=np.maximum(np.linalg.norm(Z,axis=0),1e-12)
            cor=(Z*prior).sum(0)
            sc=cor@np.array([1,1,1,.3])
            key=tuple(ma.tolist())
            if key not in best or sc>best[key][0]:best[key]=(float(sc),cor)
        ordered=sorted(best.items(),key=lambda x:-x[1][0])
        print("\ngate",gate,"minor coefficient",alpha)
        for f,z in ordered[:5]:print(f,z)
        print("leading-map rank",1+[x[0] for x in ordered].index(lead),"details",best[lead])
