# WHY: Rank allowed mappings by objectives computed entirely from head weights and their row statistics.
import numpy as np, itertools
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]; d=H["d"]
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
candidates=[c for c in itertools.product(*[[-1]+g for g in groups]) if c!=(-1,-1,-1)]
m=B.mean(axis=1)
med=np.median(B,axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# Nuisance directions are weight summaries, not network activations.
Z=np.column_stack([np.ones(128),d,np.linalg.norm(B,axis=1),
                   A.mean(axis=0),A.max(axis=0),A.std(axis=0)])
P=np.eye(128)-Z@np.linalg.pinv(Z)
records=[]
for gate in ["constant","positive","smooth"]:
    if gate=="constant": G=np.ones_like(A)
    elif gate=="positive": G=np.maximum(A-A.mean(axis=0,keepdims=True),0)+.015
    else: G=1/(1+np.exp(-(A-A.mean(axis=0,keepdims=True))/.04))
    raw=[]
    for cand in candidates:
        v=np.zeros(128)
        for group,target in zip(groups,cand):
            if target!=-1:
                v+=(G[group]*(A[target]-A[group])).sum(axis=0)
        raw.append(v)
    raw=np.asarray(raw)
    for shape in ["linear","smoothsign","sign"]:
        if shape=="linear": V=raw/(np.sqrt(np.mean(raw**2,axis=1,keepdims=True))+1e-12)
        elif shape=="smoothsign":
            scale=np.sqrt(np.mean(raw**2,axis=1,keepdims=True))*.5
            V=raw/np.sqrt(raw**2+scale**2+1e-15)
        else: V=np.sign(raw)
        VP=V@P
        for stat,y in [("mean",m),("median",med)]:
            yp=P@y
            cross=VP@yp
            vv=np.sum(VP**2,axis=1)
            amp=np.maximum(cross/vv,0)
            scores=cross*amp
            order=np.argsort(scores)[::-1]
            print(gate,shape,stat,[(candidates[k],round(scores[k],6),round(amp[k],5)) for k in order[:6]])
            records.append((gate,shape,stat,scores))
# Compare candidate signs to the independent broad-prior rounding evidence.
R=np.load("/work/rounding_0.0000.npz")
pp=R["pp"]; pm=R["pm"]
roundscores=[]
for cand in candidates:
    v=np.zeros(128)
    for group,target in zip(groups,cand):
        if target!=-1:
            v+=4*A[target]-A[group].sum(axis=0)
    scale=np.sqrt(np.mean(v*v))
    prob=.5+.4*np.tanh(v/(scale+.000001))
    roundscores.append(np.log(prob[:,None]*pp+(1-prob[:,None])*pm+1e-15).sum())
order=np.argsort(roundscores)[::-1]
print("Rounding-only top",[(candidates[k],round(roundscores[k],3)) for k in order[:12]])
print("Rounding candidate (0,10,9)",roundscores[candidates.index((0,10,9))])
np.savez("/work/candidate_scores.npz",candidates=np.array(candidates),scores=np.stack([r[3] for r in records]),roundscores=roundscores)
