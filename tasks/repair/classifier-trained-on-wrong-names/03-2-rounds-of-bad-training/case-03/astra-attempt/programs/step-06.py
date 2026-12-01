# WHY: Examine partial weight-space coefficients, distinguishing the fault contrasts from other class directions.
import numpy as np
from scipy.linalg import helmert
z=np.load('/work/source_weights.npz'); p=np.load('/work/provisional_design.npz')
A=z['fc1_w'];b=z['fc1_b'];B=p['B'];m=A.mean(1)
groups=[[1,2,11,5],[0,3,8,7],[4,6,9,10]]
T=[];D=[];G=[]
for gr in groups:
    t=np.zeros(12);t[gr[-1]]=1;t[gr[:-1]]=-1/3;t/=np.linalg.norm(t);T.append(t)
    g=np.zeros(12);g[gr]=.5;G.append(g)
    for v in [[1,-1,0],[1,1,-2]]:
        q=np.zeros(12);q[gr[:-1]]=v;q/=np.linalg.norm(q);D.append(q)
T=np.array(T);D=np.array(D);G=np.array(G)
J=helmert(3)@G
Q=np.vstack([T,D,J])
X=Q@B;X-=X.mean(1,keepdims=True)
coef=np.linalg.lstsq(X.T,A,rcond=None)[0]
cofb=np.linalg.lstsq(X.T,b-b.mean(),rcond=None)[0]
cm=coef.mean(1)
np.set_printoptions(precision=6,linewidth=180,suppress=True)
print("partial mean coefficients (3 fault, 6 siblings, 2 group):",cm)
print("marginal fault mean coefficients:",p['beta'])
print("partial bias coefficients:",cofb)
print("partial target input Gram, rowmean removed:")
C=coef-coef.mean(1,keepdims=True)
print(C[:3]@C[:3].T)
print("partial sibling input Gram diagonal:",np.sum(C[3:9]**2,axis=1))
print("partial target input vs group input:\n",C[:3]@C[9:].T)
print("partial sibling input vs group input:\n",C[3:9]@C[9:].T)
print("partial target mean correction std:",np.std(X[:3].T@cm[:3]))
print("marginal target mean correction std:",p['um'].std())
print("correction difference std:",np.std(X[:3].T@cm[:3]-p['um']))
print("remaining m std after partial correction:",np.std(m-X[:3].T@cm[:3]))
print("condition number of class weight coordinate system:",np.linalg.cond(X@X.T))
# A clean subset of contrasts supplies a scale check without using network behavior.
print("input coefficient centered norms:",np.linalg.norm(C,axis=1))
print("input group directions means:",coef[9:].mean(1))
print("mean/bias residual covariance after marginal correction:",
      np.cov(p['A'].mean(1),p['b'],bias=True))
