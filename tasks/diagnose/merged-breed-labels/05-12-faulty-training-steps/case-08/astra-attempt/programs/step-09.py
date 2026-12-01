# WHY: Remove shift-invariant fc1 row-shape effects and compare weight-derived merge signatures; all observations are weight statistics.
import numpy as np, itertools
from scipy.stats import skew, kurtosis
z=np.load("/work/head.npz"); A,F,d=z["A"],z["F"],z["d"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
cs=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
y=F.mean(1); sd=F.std(1); sk=skew(F,axis=1); ku=kurtosis(F,axis=1)
print("Row-mean correlations: std, skew, kurtosis, bias:",
      [np.corrcoef(y,t)[0,1] for t in [sd,sk,ku,d]])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
V=[]
for c in cs:
    q=np.zeros(12)
    for g,t in zip(groups,c):
        if t!=-1:q[g]=-1;q[t]=3
    V.append(q@A)
V=np.array(V)
U,S,_=np.linalg.svd(F-y[:,None],full_matrices=False)
K=(U*(1/(1+2*np.maximum(S*S-.35,0))))@U.T
for shapes in [[],[sd],[sd,sk],[sd,sk,ku],[sd,sk,ku,d]]:
    X=np.column_stack([np.ones(128)]+shapes)
    R=np.eye(128)-X@np.linalg.pinv(X)
    print("\nNuisance shape count",len(shapes),"remaining mean std",np.std(R@y))
    for trans in ["linear","tanh","sign"]:
        T=V.copy()
        if trans=="tanh":T=np.tanh(2*T/T.std(1,keepdims=True))
        if trans=="sign":T=np.sign(T)
        K2=R@K@R
        scores=(T@K2@y)/np.sqrt(np.einsum("ij,jk,ik->i",T,K2,T))
        order=np.argsort(scores)[::-1]
        print(trans,[(cs[i],round(float(scores[i]),5)) for i in order[:5]])
        print("B choices, A1 C8:",
              [(t,round(float(scores[cs.index((1,t,8))]),5)) for t in [-1,2,4,7,9]])
print("\nClass-support-weighted contrasts (heuristic directions derived from fc2 weights):")
for support in ["uniform","soft","positive"]:
    V=[]
    centered=A-A.mean(1,keepdims=True)
    Z=centered/A.std(1,keepdims=True)
    if support=="uniform":Q=np.ones_like(A)
    if support=="soft":Q=1/(1+np.exp(-Z))
    if support=="positive":Q=np.maximum(Z,0)
    for c in cs:
        v=np.zeros(128)
        for g,t in zip(groups,c):
            if t!=-1:
                for s in g:
                    if s!=t:v+=(A[t]-A[s])*Q[s]
        V.append(v)
    V=np.array(V)
    for trans in ["linear","tanh","sign"]:
        T=V.copy()
        if trans=="tanh":T=np.tanh(2*T/T.std(1,keepdims=True))
        if trans=="sign":T=np.sign(T)
        T-=T.mean(1,keepdims=True)
        scores=(T@K@y)/np.sqrt(np.einsum("ij,jk,ik->i",T,K,T))
        order=np.argsort(scores)[::-1]
        print(support,trans,[(cs[i],round(float(scores[i]),5)) for i in order[:5]])
