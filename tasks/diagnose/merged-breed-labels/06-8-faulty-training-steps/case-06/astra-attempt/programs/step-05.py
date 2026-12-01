# WHY: Rank legal mappings by alignment between head-weight summaries and analytically derived weight-shift directions.
import numpy as np, itertools
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
r=a.mean(1)
n=v.std(0)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
Q=np.linalg.qr(base)[0]
def resid(z):
    return z-Q@(Q.T@z)
rr=resid(r)
vc=v-v.mean(1,keepdims=True)
candidates=[x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)]
for kind in ["linear","tanh","sign"]:
    ranks=[]
    for cand in candidates:
        d=sum((4*vc[t]-vc[g].sum(0) for g,t in zip(groups,cand) if t!=-1),np.zeros(128))
        if kind=="tanh":
            d=np.tanh(d/.20)
        elif kind=="sign":
            d=np.sign(d)
        dr=resid(d)
        alpha=(rr@dr)/(dr@dr)
        e=rr-alpha*dr
        ranks.append((e@e,cand,alpha,np.corrcoef(rr,dr)[0,1]))
    ranks.sort()
    print("\n",kind,"top weight-alignment candidates")
    for val,cand,alpha,corr in ranks[:15]:
        print(cand,"SSE",round(val,7),"scale",round(alpha,6),"corr",round(corr,4))
    print("Holding B=8 and C=10:")
    for val,cand,alpha,corr in ranks:
        if cand[1:]==(8,10):
            print(cand,"SSE",round(val,7),"scale",round(alpha,6),"corr",round(corr,4))
np.savez("/work/alignment.npz",rowmean=r,base=base,fc2=v)
