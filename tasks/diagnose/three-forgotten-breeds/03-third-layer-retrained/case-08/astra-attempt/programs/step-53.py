# WHY: Compare triplet hypotheses against a parameter residual using weight-derived class similarities and update directions only.
import numpy as np
from scipy.special import softmax
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz");G=np.load("/work/weight_diagnostics.npz")
H=np.load("/work/hypotheses.npy")
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
K3=W["conv3_w"].sum((2,3));K4=G["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
b=W["conv3_b"];M=K3/rn[:,None]
v=lsq_linear(np.vstack([M,np.eye(64)]),np.r_[-b/rn,np.full(64,.3)],bounds=(0,1.5)).x
r=(b+K3@v)/rn
all_scores=[]; tags=[]
for embedding in ["C","F"]:
    E=G[embedding];E=E/np.linalg.norm(E,axis=1,keepdims=True)
    similarity=E@E.T
    for temp in [0.,4.,10.]:
        coeff=[]
        for mask in H:
            target=np.exp(temp*similarity)
            target[:,mask.astype(bool)]=0
            target/=target.sum(1,keepdims=True)
            coeff.append(mask@target-mask)
        coeff=np.array(coeff)
        for rf in [.25,.5,1.]:
            D=G["F"]@K6@K5@(np.eye(96)+rf*K4)
            for adam in [0.,1.]:
                cn=np.sqrt(np.mean(D**2,axis=0))
                T=(D/cn[None]**adam)/rn[None]
                directions=coeff@T
                score=(directions@r)/np.linalg.norm(directions,axis=1)
                all_scores.append(score); tags.append((embedding,temp,rf,adam))
                if rf==.5:
                    top=np.argsort(-score)[:5]
                    print(embedding,temp,"Adam",adam,
                          [(np.flatnonzero(H[k]).tolist(),round(float(score[k]),3)) for k in top])
S=np.array(all_scores)
ranks=np.argsort(np.argsort(-S,axis=1),axis=1)
avg=ranks.mean(0)
print("\nLowest mean rank across parameter-only configurations:")
for k in np.argsort(avg)[:20]:
    print(np.flatnonzero(H[k]).tolist(),"mean rank",round(float(avg[k]),1),
          "best/worst",int(ranks[:,k].min()),int(ranks[:,k].max()))
np.savez("/work/triplet_weight_mechanism.npz",scores=S,ranks=ranks,tags=np.array(tags,dtype=str))
