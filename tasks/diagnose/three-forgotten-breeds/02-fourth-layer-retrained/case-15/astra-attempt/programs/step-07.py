# WHY: Test sparse weight-space decompositions at fixed centering levels and covariance-weighted kernel gains.
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); st=np.load('/work/centering.npz'); ds=np.load('/work/directions.npz')
b=z['conv4_b']; K=st['K']; k=K.sum(1)
for name in ['signed','Fcpositive','positive_paths_0.5']:
    D=ds[name]; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
    Dc=D-D.mean(1,keepdims=True)
    print("\nSPARSE",name)
    for m in [.45,.5,.55,.6,.65,.7,.75]:
        r=b+m*k; r-=r.mean()
        rec=[]
        for T in combinations(range(16),3):
            a,err=nnls(-Dc[list(T)].T,r)
            rec.append((err,T,a))
        rec.sort(key=lambda q:q[0])
        print("m",m,[(t,round(e*e,2),np.round(a,2).tolist()) for e,t,a in rec[:3]])
F3=z['conv3_w'].reshape(96,-1)
M3=z['conv3_w'].sum((2,3))
for label,A in [('filter',F3),('sum',M3)]:
    C=A@A.T
    C=C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
    Cr=(np.sqrt(np.maximum(1-C*C,0))+(np.pi-np.arccos(np.clip(C,-1,1)))*C-1)/(np.pi-1)
    for tag,S in [('linear',C),('arc',Cr)]:
        for mix in [0.25,.75,1]:
            S2=(1-mix)*np.eye(96)+mix*S
            D=ds['signed']; D=D-D.mean(0); D=D/np.linalg.norm(D,axis=1,keepdims=True)
            gain=np.einsum('ij,ij->i',D@K@S2,D)/np.einsum('ij,ij->i',D@S2,D)
            print("GAIN",label,tag,mix,np.round(gain,2),"lowest",np.argsort(gain)[:6])
