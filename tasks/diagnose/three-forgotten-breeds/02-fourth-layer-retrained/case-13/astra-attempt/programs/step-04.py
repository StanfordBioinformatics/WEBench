# WHY: Decompose a conv4 weight/bias inconsistency using only downstream weight directions.
import numpy as np
from itertools import combinations
w=np.load("/work/source_weights.npz"); z=np.load("/work/geometry1.npz")
D=z["D"]; b=w["conv4_b"]; s=z["C4"].sum(1)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
D=D-D.mean(1,keepdims=True)
Dn=D/np.linalg.norm(D,axis=1,keepdims=True)
# Ridge decomposition in the class-weight span, not a fit to network behavior.
print("class direction correlation:")
print(np.round(Dn@Dn.T,2))
print("mu; class coefficients, with modest ridge")
for mu in [.35,.45,.55,.65,.75,.85]:
    target=b+mu*s; target-=target.mean()
    for ridge in [.05,.3]:
        coef=np.linalg.solve(Dn@Dn.T+ridge*np.eye(16),Dn@target)
        print(mu,ridge,np.round(coef,3),"lowest",np.argsort(coef)[:5])
for ridge in [0,.05,.2,1,5]:
    X=np.column_stack([np.ones(96),s,Dn.T])
    reg=np.diag([0,0]+[ridge]*16)
    coef=np.linalg.lstsq(X.T@X+reg,X.T@b,rcond=None)[0]
    r=b-X@coef
    print("joint ridge",ridge,"mu",-coef[1],"intercept",coef[0],
          "coeff",np.round(coef[2:],3),"resnorm",np.linalg.norm(r))
# Fixed analytic sparse gradient model: b = constant - mu*sum(W) - a*sum(class directions).
for normed in [True,False]:
    Q=Dn if normed else D/np.linalg.norm(D,axis=1).mean()
    results=[]
    for S in combinations(range(16),3):
        v=Q[list(S)].sum(0)
        X=np.column_stack([np.ones(96),s,v])
        c=np.linalg.lstsq(X,b,rcond=None)[0]
        err=np.linalg.norm(b-X@c)
        if c[2]<0 and .25 < -c[1] < 1.1:
            results.append((err,S,-c[1],c[2]))
    print("sparse equal-direction model normalized",normed)
    for item in sorted(results)[:15]: print(item)
