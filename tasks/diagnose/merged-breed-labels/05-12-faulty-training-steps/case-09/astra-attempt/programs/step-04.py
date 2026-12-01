# WHY: Test robustness of the relabelling signature using weight-only projections and low-rank decompositions.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
choices=[ch for ch in itertools.product(*[[-1]+g for g in groups]) if ch!=(-1,-1,-1)]
D=np.stack([sum((4*B[t]-B[g].sum(0) for g,t in zip(groups,ch) if t>=0),start=np.zeros(128)) for ch in choices],axis=1)
r=A.mean(1)
U,s,V=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
def resid(x,X):
    return x-X@np.linalg.lstsq(X,x,rcond=None)[0]
descriptors=np.column_stack([np.ones(128),a,A.std(1),B.mean(0),np.linalg.norm(B-B.mean(0),axis=0),B.max(0)])
for mode in ["nuisance","fc2-span","svd3","svd6","svd10","svd16","svd24"]:
    if mode=="nuisance": X=descriptors
    elif mode=="fc2-span": X=np.column_stack([descriptors,B.T])
    else: X=np.column_stack([descriptors,U[:,:int(mode[3:])]])
    rr=resid(r,X)
    print("\n",mode,"residual SD",round(rr.std(),6))
    for scale in [0,.05,.1,.2,.4,2]:
        T=np.sign(D) if scale==0 else np.tanh(D/scale)
        T=resid(T,X)
        scores=rr@T/(np.linalg.norm(rr)*np.linalg.norm(T,axis=0))
        order=np.argsort(scores)[::-1]
        print("scale",scale,[(choices[k],round(scores[k],3)) for k in order[:5]],
              "C4 rank",list(order).index(choices.index((-1,-1,4)))+1)
print("\nAlternative row location statistics, nuisance adjusted")
for q in [0,.05,.1,.2,.3,.4]:
    if q==0:loc=A.mean(1)
    else:
        sa=np.sort(A,axis=1); n=int(q*128)
        loc=sa[:,n:128-n].mean(1)
    rr=resid(loc,descriptors)
    T=resid(np.tanh(D/.1),descriptors)
    scores=rr@T/(np.linalg.norm(rr)*np.linalg.norm(T,axis=0))
    order=np.argsort(scores)[::-1]
    print(q,[(choices[k],round(scores[k],3)) for k in order[:5]])
np.savez("/work/candidate_directions.npz",choices=np.array(choices),D=D)
