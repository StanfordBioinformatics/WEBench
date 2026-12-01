# WHY: Assess channel consistency and residual nonlinear structure using only the two head weight matrices.
import numpy as np, itertools
D=np.load("/work/head.npz"); A=D["A"]; B=D["B"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
X=np.column_stack([np.ones(128),A.T])
C=np.linalg.lstsq(X,B,rcond=None)[0]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for g in groups:
    print("group",g)
    for t in g:
        con=C[t+1]-C[[j+1 for j in g if j!=t]].mean(0)
        print(t,"channel contrast mean,median,quartiles,positive fraction",
              con.mean(),np.median(con),np.quantile(con,[.25,.75]),np.mean(con>0))
P=np.eye(128)-X@np.linalg.pinv(X)
y=P@B.mean(1)
for s in [.5,1.,2.]:
    ranks=[]
    details={}
    for ts in itertools.product(*[[-1]+g for g in groups]):
        if ts==(-1,-1,-1):continue
        ds=np.array([A[t]-A[c] for g,t in zip(groups,ts) if t>=0 for c in g if c!=t])
        raw=np.tanh(s*ds.sum(0)/np.sqrt(np.sum(ds**2,axis=0)+1e-15))
        u=P@raw
        corr=float(y@u/np.sqrt((y@y)*(u@u)))
        ranks.append((corr,ts))
        details[ts]=corr
    print("nonlinear residual, scale",s,"top",sorted(ranks,reverse=True)[:5])
    print("fixed leading alternatives",[(t,details[t]) for t in [(0,1,9),(-1,1,9),(0,-1,9),(0,1,-1)]])
