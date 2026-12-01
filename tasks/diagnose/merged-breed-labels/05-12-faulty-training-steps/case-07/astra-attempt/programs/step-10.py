# WHY: Compare fixed relabelling hypotheses using only head-weight statistics, allowing pretrained weight-strength differences as nuisance structure.
import numpy as np, itertools
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
states=list(itertools.product(*[[-1]+g for g in groups]))
states=[s for s in states if s!=(-1,-1,-1)]
mu=V.mean(1)
Vc=V-V.mean(1,keepdims=True)
A0=A-A.mean(1,keepdims=True)
features={
    "row variance":np.mean(Vc**2,axis=1),
    "row skew moment":np.mean(Vc**3,axis=1),
    "fc1-aligned strength":np.sum((Vc@A0)**2,axis=1),
}
print("class weight-strength statistics")
for k,z in features.items(): print(k,z)
for name,z in features.items():
    z=(z-z.mean())/z.std()
    B=np.stack([np.ones(12),z],1)
    coef=np.linalg.lstsq(B,mu,rcond=None)[0]
    print("baseline",name,"coef",coef,"residual",mu-B@coef)
    scores=[]
    for s in states:
        shift=np.zeros(12)
        for g,t in zip(groups,s):
            if t!=-1:
                shift[g]=-.009
                shift[t]=.008
        beta=np.linalg.lstsq(B,mu-shift,rcond=None)[0]
        r=mu-shift-B@beta
        scores.append((np.sum(r*r),s,beta))
    print("best weight-mean models:",sorted(scores,key=lambda v:v[0])[:10])
print("\nPartial common-shift alignment")
C=W["conv6_w"].reshape(128,-1)
q=W["attn_q"]
zlist=[W["conv6_b"], C.mean(1),np.linalg.norm(C,axis=1),q]
Z=np.stack([(z-z.mean())/(z.std()+1e-10) for z in zlist],1)
print("attn q range/mean/std",q.min(),q.max(),q.mean(),q.std())
Y=A@Z/128
Vc=V-V.mean(0)
for ix in [[],[0],[1],[2],[3],[0,1],[0,1,3],[0,1,2,3]]:
    B=np.column_stack([np.ones(128),a,Y[:,ix]])
    r=A.mean(1)-B@np.linalg.lstsq(B,A.mean(1),rcond=None)[0]
    coef=np.linalg.lstsq(Vc.T,r,rcond=None)[0]
    print("removed bias and conv6 summaries",ix,"class alignment",coef)
print("\nEXECUTE summary, first 64 fixed probes")
L=np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(1,5)])
print("mean logits",L.mean(0))
print("global winners",np.bincount(L.argmax(1),minlength=12))
for g in groups:
    print("group",g,"within-group winners",np.bincount(L[:,g].argmax(1),minlength=4))
