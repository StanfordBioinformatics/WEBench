# WHY: Test the class specificity of the conv4 bias/row-sum anomaly using only weight matrices.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz"); ds=np.load("/work/directions.npz")
C=np.load("/work/weightdiag.npz")["C"]
for name in ["linear","fc2_positive","fc1_positive","head_positive"]:
    D=ds[name]; D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print("\nDIRECTION",name,"singular",np.round(np.linalg.svd(D,compute_uv=False),3))
    for mu in [.3,.4,.5,.6]:
        r=z["conv4_b"]+mu*C.sum(1)
        raw=D@r
        print("mu",mu,"raw",np.round(raw,2))
        for ridge in [.1,.5,1.]:
            coeff=np.linalg.solve(D@D.T+ridge*np.eye(16),raw)
            print(" ridge",ridge,np.round(coeff,2),"lowest",np.argsort(coeff)[:5])
    # Rank every triple by a nonnegative weight-only directional decomposition.
    mu=.45; r=z["conv4_b"]+mu*C.sum(1)
    # Remove uniform per-group components, which have no class-specific interpretation.
    P=np.eye(96)
    for g in range(4):
        s=slice(g*24,(g+1)*24); P[s,s]-=np.ones((24,24))/24
    T=D@P; v=P@r
    results=[]
    for inds in combinations(range(16),3):
        a,res=nnls(-T[list(inds)].T,v)
        results.append((res,inds,a))
    results.sort(key=lambda t:t[0])
    print("Top triple decompositions (not behavior fitting)")
    for res,inds,a in results[:8]:
        print(inds,"residual",round(res,3),"coeff",np.round(a,3))
D=ds["linear"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
print("\nlinear direction cosine matrix")
print(np.round(D@D.T,2))
