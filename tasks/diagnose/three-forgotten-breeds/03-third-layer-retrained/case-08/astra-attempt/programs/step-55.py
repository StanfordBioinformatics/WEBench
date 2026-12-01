# WHY: Assess stability of the parameter-only triplet comparison across channel subsets.
import numpy as np
from scipy.special import softmax
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz");G=np.load("/work/weight_diagnostics.npz")
H=np.load("/work/hypotheses.npy")
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
K3=W["conv3_w"].sum((2,3));M=K3/rn[:,None]
b=W["conv3_b"];K4=G["K4"]
D=G["F"]@W["conv6_w"].sum((2,3))@W["conv5_w"].sum((2,3))@(np.eye(96)+.5*K4)
C=G["C"];C=C/np.linalg.norm(C,axis=1,keepdims=True);S=C@C.T
coef=[]
for mask in H:
    z=4*S.copy();z[:,mask.astype(bool)]=-1000
    coef.append(mask@softmax(z,axis=1)-mask)
P=np.array(coef)@(D/rn[None])
v=lsq_linear(np.vstack([M,np.eye(64)]),np.r_[-b/rn,np.full(64,.3)],bounds=(0,1.5)).x
r=(b+K3@v)/rn
for typ in ["group","leave-group-out"]:
    for g in range(4):
        inds=np.arange(24*g,24*(g+1))
        if typ=="leave-group-out":inds=np.setdiff1d(np.arange(96),inds)
        score=(P[:,inds]@r[inds])/(np.linalg.norm(P[:,inds],axis=1)+1e-12)
        top=np.argsort(-score)[:5]
        print(typ,g,[(np.flatnonzero(H[k]).tolist(),round(float(score[k]),3)) for k in top])
rng=np.random.default_rng(283)
wins=np.zeros(560,int);ranks=[]
for _ in range(1000):
    inds=rng.choice(96,72,replace=False)
    score=(P[:,inds]@r[inds])/(np.linalg.norm(P[:,inds],axis=1)+1e-12)
    wins[score.argmax()]+=1
    ranks.append(np.argsort(np.argsort(-score)))
ranks=np.array(ranks)
print("Channel-subset stability (not statistical confidence about the true labels):")
for k in np.argsort(-wins)[:12]:
    print(np.flatnonzero(H[k]).tolist(),"top count",int(wins[k]),"median rank",float(np.median(ranks[:,k])))
for triplet in [[0,5,12],[0,5,13],[5,12,13],[11,12,13],[10,12,13],[2,12,15]]:
    mask=np.zeros(16);mask[triplet]=1
    k=np.flatnonzero((H==mask).all(1))[0]
    pred=P[k];scale=max(0,float(pred@r/(pred@pred)))
    print("triplet",triplet,"alignment",round(float(pred@r/np.linalg.norm(pred)),3),
          "residual norm after scalar weight fit",round(float(np.linalg.norm(r-scale*pred)),3))
