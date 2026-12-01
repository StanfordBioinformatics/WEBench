# WHY: Compare the 124 allowed relabellings through their predicted weight-shift directions, not network behavior.
import numpy as np, itertools
f=np.asarray(W["fc1_w"]); a=np.asarray(W["fc2_w"])
b=np.asarray(W["fc1_b"])
groups=([0,1,4,7],[2,3,8,10],[5,6,9,11])
s=f.sum(1)
print("fc1 bias / fc2 row correlations",
      np.round([np.corrcoef(b,r)[0,1] for r in a],4))
ac=a-a.mean(0,keepdims=True)
z=np.column_stack([np.ones(128),ac.T])
cb=np.linalg.lstsq(z,b,rcond=None)[0][1:]
print("fc1 bias coefficients",np.round(cb,5))
for group in groups:
    print("bias contrasts",[(j,round(cb[j]-cb[[k for k in group if k!=j]].mean(),5)) for j in group])

# A merged group has target-frequency contrast +3 at its receiver and -1 at its other labels.
# Since pooled features are nonnegative, this predicts a common incoming-weight shift
# aligned with fc2.T @ contrast. Fit only to supplied weights.
records=[]
for opts in itertools.product(*[[None]+list(g) for g in groups]):
    if all(t is None for t in opts): continue
    q=np.zeros(12)
    for g,t in zip(groups,opts):
        if t is not None:
            q[g]=-1
            q[t]=3
    d=a.T@q
    dc=d-d.mean()
    sc=s-s.mean()
    alpha=max(0,float(dc@sc/(dc@dc)))
    err=np.sum((sc-alpha*dc)**2)
    corr=np.corrcoef(s,d)[0,1]
    # Saturating alternative reflects the approximate sign normalization of Adam.
    best=(float("inf"),None,None)
    for scale in (.05,.1,.2,.4,.8,1.6):
        v=np.tanh(d/scale)
        vc=v-v.mean()
        beta=max(0,min(2.15,float(vc@sc/(vc@vc))))
        e=np.sum((sc-beta*vc)**2)
        if e<best[0]: best=(e,scale,beta)
    records.append((err,opts,alpha,corr,best))
print("Best linear weight-shift models:")
for r in sorted(records,key=lambda r:r[0])[:12]:
    print(r[1],"SSE",round(r[0],3),"scale",round(r[2],3),"corr",round(r[3],4),
          "saturated SSE",round(r[4][0],3))
print("Best saturated weight-shift models:")
for r in sorted(records,key=lambda r:r[4][0])[:12]:
    print(r[1],"SSE",round(r[4][0],3),"tanh scale",r[4][1],"amplitude",round(r[4][2],3))
print("Holding A->0, B->10:")
for r in records:
    if r[1][:2]==(0,10):
        print(r[1],"linear SSE",round(r[0],3),"saturated SSE",round(r[4][0],3))
