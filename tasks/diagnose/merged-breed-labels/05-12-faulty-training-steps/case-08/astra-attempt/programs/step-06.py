# WHY: Rank relabelling hypotheses using only fc2 weight means and scales, not network behavior.
import numpy as np, itertools
from scipy.special import logsumexp
z=np.load("/work/head.npz"); A=z["A"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
choices=[[-1]+g for g in groups]
candidates=[c for c in itertools.product(*choices) if c!=(-1,-1,-1)]
means=A.mean(1); std=A.std(1)
D=[]
for c in candidates:
    d=np.zeros(12)
    for g,t in zip(groups,c):
        if t!=-1:
            d[g]=-1
            d[t]=1
    D.append(d)
D=np.array(D)
np.set_printoptions(precision=6,suppress=True)
for power in [1,2]:
    X=np.column_stack([np.ones(12),std**power])
    P=np.eye(12)-X@np.linalg.pinv(X)
    print("\nBaseline uses std power",power)
    for neg,pos in [(.008,.008),(.010,.008),(.010,.010),(.012,.010),(.012,.012)]:
        shifts=np.where(D<0,-neg,np.where(D>0,pos,0.))
        corrected=means[None,:]-shifts
        errors=np.linalg.norm(corrected@P,axis=1)**2
        order=np.argsort(errors)
        print("negative/positive shift",neg,pos)
        print([(candidates[i],round(float(np.sqrt(errors[i]/10)),6)) for i in order[:6]])
    # Candidate-specific nuisance baseline, with the update magnitude on a fixed grid.
    best=[]
    for i,c in enumerate(candidates):
        vals=[]
        for neg in np.linspace(.007,.012,11):
            for pos in np.linspace(.006,.012,13):
                delta=np.where(D[i]<0,-neg,np.where(D[i]>0,pos,0.))
                r=P@(means-delta)
                vals.append((r@r,neg,pos))
        best.append(min(vals))
    order=sorted(range(len(candidates)),key=lambda i:best[i][0])
    print("Best over shift ranges:")
    for i in order[:12]:
        print(candidates[i],best[i])
