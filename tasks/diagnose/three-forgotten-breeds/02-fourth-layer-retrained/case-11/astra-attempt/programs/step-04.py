# WHY: Measure residual-layer reinforcement or cancellation of head-derived class directions.
import numpy as np
z=np.load("/work/weights.npz"); t=np.load("/work/alignment.npz"); ds=np.load("/work/directions.npz")
C=z["conv4_w"]; A=t["A4"]
Ac=np.zeros((96,96))
for g in range(4): Ac[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1),:,1,1]
for name in ["linear","headposTrue","relayTrue","relay_firstsignedTrue"]:
    d=ds[name]
    for positive in [False,True]:
        v=np.maximum(d,0) if positive else d
        n=(v*v).sum(1)
        scores=[]
        for M in [A,Ac,A-np.diag(np.diag(A))]:
            scores.append(np.einsum("bi,ij,bj->b",v,M,v)/n)
        scores.append(np.linalg.norm(v@(np.eye(96)+A),axis=1)/np.sqrt(n))
        scores.append((v@z["conv4_b"])/np.sqrt(n))
        print(name,"positive",positive,"columns: quadratic-sum center offdiag; residual gain; bias")
        print(np.round(np.stack(scores,1),3))
# Spatial autocorrelation and central diagonal strength of each convolution.
for k in range(1,7):
    a=z[f"conv{k}_w"]
    energy=(a*a).sum()
    mean=a.mean((2,3),keepdims=True)
    frac=float((mean*mean).sum()*a.shape[2]*a.shape[3]/energy)
    print("layer",k,"spatial-mean energy fraction",round(frac,4))
