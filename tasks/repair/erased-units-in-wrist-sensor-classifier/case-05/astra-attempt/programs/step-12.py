# WHY: Compare Gram matrices built entirely from weights, including temporal projections and arc-cosine similarities.
import numpy as np
from scipy.fft import dct
D=np.load("/work/source_weights.npz")
A=D["W1"]; B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
q=np.triu_indices(len(active),1)
def corr(x,y): return np.corrcoef(np.asarray(x).ravel(),np.asarray(y).ravel())[0,1]
Cs={"raw":C,"center":C-C.mean(0),"W4prod":E@C}
F=np.c_[np.ones(320),D["b3"],E.T]
for lam in [.1,1,10]:
    R=lam*np.eye(F.shape[1]);R[0,0]=1e-8
    Cs["denoise"+str(lam)]=F@np.linalg.solve(F.T@F+R,F.T@C)
Gs={k:v.T@v for k,v in Cs.items()}
print("raw W2 Gram versus downstream Grams")
for name,G in Gs.items(): print(name,corr((B[active]@B[active].T)[q],G[np.ix_(active,active)][q]))
T=np.c_[dct(A[:,:48],norm="ortho",axis=1),dct(A[:,48:],norm="ortho",axis=1)]
records=[]; kernels={}
for nfreq in [1,2,4,8,16,48]:
    for bs in [0,1,2,4]:
        F=np.c_[T[:,:nfreq],T[:,48:48+nfreq],bs*D["b1"]]
        G=F@F.T
        s=np.sqrt(np.diag(G))
        co=np.clip(G/(s[:,None]*s[None,:]+1e-20),-1,1)
        arc=s[:,None]*s[None,:]*(np.sqrt(1-co*co)+(np.pi-np.arccos(co))*co)/(2*np.pi)
        for typ,K in [("linear",G),("arc",arc),("arc_center",arc-np.outer(s,s)/(2*np.pi))]:
            name=f"{nfreq}_{bs}_{typ}"
            kernels[name]=K
            bg=B[active]@K@B[active].T
            for gn,Gc in Gs.items():
                records.append((corr(bg[q],Gc[np.ix_(active,active)][q]),name,gn))
print("highest cross-layer Gram correlations")
for r in sorted(records,reverse=True)[:20]:print(r)
# Additional summaries of first-layer weights.
print("A temporal singular std",np.round(T.std(0),3))
print("mean/bias cross relationships")
V=np.c_[B.mean(1),D["b2"],B@D["b1"],B@np.linalg.norm(A,axis=1)]
Z=np.c_[C.mean(0),C.T@D["b3"],np.linalg.norm(C,axis=0),np.linalg.norm(E@C,axis=0)]
print(np.round(np.corrcoef(np.c_[V[active],Z[active]].T)[:4,4:],3))
np.savez("/work/weight_geometries.npz",**kernels)
