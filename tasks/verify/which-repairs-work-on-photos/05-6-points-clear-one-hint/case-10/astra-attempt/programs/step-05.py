# WHY: Test candidate update scales against float32 weight quantization, a weight-only construction fingerprint.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
def lattice_score(X):
    F=X.astype(np.float32)
    spacing=np.abs(np.spacing(F)).astype(np.float64)
    return np.median(np.abs(X-F)/np.maximum(spacing,1e-30)), np.mean(np.abs(X-F)/np.maximum(spacing,1e-30))
for j in [0,1,4,5,6,9]:
    X=D[j].copy()
    if j==1: X[3,-1]-=.525
    if j==5: X[[1,3,6],-1]+=1.2
    use=np.arange(12) if j!=9 else np.array([0,5,7,10])
    scores=[]
    for a in np.arange(.1,3.0001,.0025):
        score=lattice_score((B+X/a)[use])
        scores.append((score[1],score[0],a))
    scores.sort()
    print("candidate",j,"best scale fingerprints (mean, median, strength)",scores[:12])
    for a in [.45,.49,.6,.75,.8,.9,1.,1.2,1.6,1.77]:
        print(" ",a,lattice_score((B+X/a)[use]))
