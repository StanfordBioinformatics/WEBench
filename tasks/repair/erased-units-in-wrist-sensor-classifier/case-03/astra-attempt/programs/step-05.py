# WHY: Compare weight-derived bottleneck Gram matrices; all products are between weight tensors.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
pairs=np.triu_indices(len(good),1)
def off(G): return G[np.ix_(good,good)][pairs]
def co(x,y): return np.corrcoef(x,y)[0,1]
U={}
U["identity"]=B@B.T
U["center_cols"]=(B-B.mean(1)[:,None])@(B-B.mean(1)[:,None]).T
for t in [0,1,3,10]:
    F=np.c_[A,a*t]
    P=B@F
    U["linear_bias"+str(t)]=P@P.T
    G=F@F.T
    norm=np.sqrt(np.diag(G))
    cos=np.clip(G/(norm[:,None]*norm[None,:]),-1,1)
    K=norm[:,None]*norm[None,:]*(np.sqrt(np.maximum(1-cos*cos,0))+(np.pi-np.arccos(cos))*cos)/(2*np.pi)
    U["angular_bias"+str(t)]=B@K@B.T
Q=np.c_[dct(A[:,:48],norm="ortho",axis=1),dct(A[:,48:],norm="ortho",axis=1)]
for nf in [1,2,3,6,12,24]:
    F=np.c_[Q[:,:nf],Q[:,48:48+nf],a]
    P=B@F
    U["dct"+str(nf)]=P@P.T
    F-=F.mean(0)
    G=F@F.T
    dd=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G
    for scale in [.3,1,3]:
        K=np.exp(-dd/(scale*np.median(dd)))
        H=np.eye(320)-np.ones((320,320))/320
        U[f"rbf{nf}_{scale}"]=B@H@K@H@B.T
V={}
for trans,F in [("raw",C),("tanh1",np.tanh(C/.1)),("tanh2",np.tanh(C/.2)),("pos",np.maximum(C,0))]:
    V[trans]=F.T@F
    for name,H in [("D",D),("Dc",D-D.mean(0)),("b3",c[None,:])]:
        P=H@F
        V[trans+"_"+name]=P.T@P
    for center in [False,True]:
        DD=D-D.mean(0) if center else D
        u,s,v=np.linalg.svd(DD,full_matrices=False)
        for nf in [4,8,16,32,40]:
            P=v[:nf]@F
            V[f"{trans}_proj{center}{nf}"]=P.T@P
res=[]
for un,UG in U.items():
    for vn,VG in V.items():
        res.append((co(off(UG),off(VG)),un,vn))
print("best pairs",sorted(res,reverse=True)[:40])
print("best by upstream")
for un in U:
    best=max((r for r in res if r[1]==un))
    print(un,best[0],best[2])
np.savez("/work/weight_grams.npz",**{"U_"+k:v for k,v in U.items()},**{"V_"+k:v for k,v in V.items()})
