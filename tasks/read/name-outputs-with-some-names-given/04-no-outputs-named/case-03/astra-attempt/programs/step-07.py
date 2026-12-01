# WHY: Use matrix decompositions of weights to compare class-to-color coefficient alignments.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/weights.npz")
F=D["fc2_w"]-D["fc2_w"].mean(0)
mats={}
grams={}
mats[7]=D["fc1_w"]
grams[7]=mats[7]@mats[7].T
for i in range(2,7):
    w=D[f"conv{i}_w"].copy()
    if i==4:
        full=np.zeros((96,96,3,3))
        for g in range(4):full[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        full[:,:,1,1]+=np.eye(96)
        w=full
    mats[i]=w.sum((2,3))
    flat=w.reshape(len(w),-1)
    grams[i]=flat@flat.T
dc=D["conv1_w"].sum((2,3))
edges=np.linalg.norm(D["conv1_w"].sum(1).reshape(32,-1),axis=1)
feat=np.column_stack([dc.sum(1),dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,edges])
results={}
for power in [-1,-.5]:
    for ridge in [.03,.3,3]:
        transforms={}
        for i in mats:
            ev,Q=eigh(grams[i])
            transforms[i]=(Q*(np.maximum(ev,0)+ridge*np.mean(ev))**power)@Q.T@mats[i]
        for clip in [False,True]:
            z=F.copy()
            for i in range(7,1,-1):
                if clip:z=np.maximum(z,0)
                z=z@transforms[i]
            key=f"{power}_{ridge}_{clip}"
            results[key]=z
            score=z@feat
            score=(score-score.mean(0))/(score.std(0)+1e-20)
            print(key,"luma/warmth/green/edge")
            print(np.round(score,2))
np.savez("/work/whitened_paths.npz",**results)
