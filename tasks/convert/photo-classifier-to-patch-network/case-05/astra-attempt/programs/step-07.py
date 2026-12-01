# WHY: Build E by parameter-space projection and weighted clustering of translated
# conv1 kernels. No network is evaluated and no behavioral targets are used.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
met=np.load("/work/input_metric.npz")
C=met["C"]; coef=met["coef"]; colors=met["colors"]; lengths=met["lengths"]
yy,xx=np.mgrid[:8,:8]; inside=np.stack([yy.ravel(),xx.ravel()],1)
yy,xx=np.mgrid[-2:9,-1:8]; extended=np.stack([yy.ravel(),xx.ravel()],1)
def crosscov(a,b):
    d2=((a[:,None]-b[None,:])**2).sum(2)
    out=np.zeros((3*len(a),3*len(b)))
    j=0
    for col in colors:
        for l in lengths:
            R=(d2==0).astype(float) if l==0 else np.exp(-d2/(2*l*l))
            out+=coef[j]*np.kron(np.outer(col,col),R)
            j+=1
    return out
Ce=crosscov(extended,extended)
T=cho_solve(cho_factor(C+1e-4*np.eye(192)),crosscov(extended,inside).T).T
for j,(y,x) in enumerate(extended):
    if 0<=y<8 and 0<=x<8:
        for ch in range(3):
            T[ch*len(extended)+j]=0
            T[ch*len(extended)+j,ch*64+y*8+x]=1
index={tuple(p):i for i,p in enumerate(extended)}
Ffull=np.zeros((32*15,3*len(extended)))
for ch in range(32):
    for ky in range(5):
        for kx in range(3):
            row=ch*15+ky*3+kx
            cy=3+2*(ky-2); cx=3+2*(kx-1)
            for ic in range(3):
                for y in range(3):
                    for x in range(5):
                        Ffull[row,ic*len(extended)+index[(cy+y-1,cx+x-2)]]+=w["conv1_w"][ch,ic,y,x]
F=Ffull@T
ev,U=np.linalg.eigh(C)
L=U*np.sqrt(np.maximum(ev,0))
Z=F@L
importance=np.load("/work/first_importance.npy")
importance=(importance/np.mean(importance))**2
# Preserve every channel. Merge only translations of the same supplied filter.
groups=[]
for ch in range(32):
    groups.append([{"ids":[ch*15+j],"z":Z[ch*15+j].copy()} for j in range(15)])
while sum(len(g) for g in groups)>128:
    best=None
    for ch,g in enumerate(groups):
        for a in range(len(g)):
            for b in range(a):
                na=len(g[a]["ids"]); nb=len(g[b]["ids"])
                cost=importance[ch]*na*nb/(na+nb)*np.sum((g[a]["z"]-g[b]["z"])**2)
                if best is None or cost<best[0]:best=(cost,ch,a,b)
    _,ch,a,b=best
    ga,gb=groups[ch][a],groups[ch][b]
    na=len(ga["ids"]); nb=len(gb["ids"])
    new={"ids":ga["ids"]+gb["ids"],"z":(na*ga["z"]+nb*gb["z"])/(na+nb)}
    groups[ch]=[v for j,v in enumerate(groups[ch]) if j not in (a,b)]+[new]
E=[]; channels=[]
for ch,g in enumerate(groups):
    for cl in g:
        f=F[cl["ids"]].mean(0)
        sd=np.sqrt(f@C@f)
        E.append(f*met["sigma"][ch]/max(sd,1e-12))
        channels.append(ch)
E=np.array(E); channels=np.array(channels)
# Positive, within-channel coefficients project the original parameter rows onto E.
H=np.zeros((480,128))
for ch,g in enumerate(groups):
    cols=np.flatnonzero(channels==ch)
    for cl,j in zip(g,cols):
        ids=cl["ids"]
        H[ids,j]=np.maximum(0,F[ids]@C@E[j]/(E[j]@C@E[j]))
mu_input=np.repeat(c["input_mean"],64)
P0=c["beta1"][channels]-E@mu_input
mut=c["mu1"][channels]
err=F-H@E
print("features allocated by channel",np.bincount(channels,minlength=32))
print("relative projected-filter metric error",
      np.sqrt(np.einsum("ij,jk,ik->",err,C,err)/np.einsum("ij,jk,ik->",F,C,F)))
print("E norm/range",np.linalg.norm(E),E.min(),E.max())
print("positive reconstruction coefficients",np.quantile(H[H>0],[0,.1,.5,.9,1]))
np.savez("/work/patch_embedding.npz",E=E,P0=P0,H=H,mut=mut,channels=channels,
         Ffull=Ffull,F=F,Ce=Ce,extended=extended)
