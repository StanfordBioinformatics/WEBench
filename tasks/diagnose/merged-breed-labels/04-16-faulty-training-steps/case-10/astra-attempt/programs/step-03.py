# WHY: Check robustness of the inferred merge targets using only fc2 weight order statistics.
import numpy as np
F=np.load('/work/head.npz')['F']
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
targets=[7,5,4]
np.set_printoptions(precision=6,suppress=True)
ranges=[(.60,.90),(.65,.95),(.70,.95),(.75,.95)]
for lo,hi in ranges:
    q=np.linspace(lo,hi,13)
    s=np.quantile(F,q,axis=1).mean(0)
    print("Quantile range",lo,hi,":",s)
    for group,t in zip(groups,targets):
        others=[c for c in group if c!=t]
        print("group",group,"largest",group[int(np.argmax(s[group]))],
              "target-minus-others",s[t]-s[others].mean(),
              "other spread",np.ptp(s[others]))
q=np.linspace(.65,.95,13)
s=np.quantile(F,q,axis=1).mean(0)
print("\nWeight-only centered-shift residuals by assumed winner-vs-removed contrast:")
for contrast in [.016,.020,.024,.028,.032]:
    choices=[]
    for group in groups:
        z=s[group]-s[group].mean()
        scores=[float(z@z)]
        for j in range(4):
            pattern=np.full(4,-contrast/4)
            pattern[j]+=contrast
            scores.append(float(np.sum((z-pattern)**2)))
        names=['healthy']+[str(t) for t in group]
        choices.append((names[int(np.argmin(scores))],dict(zip(names,np.round(scores,8)))))
    print(contrast,choices)

rng=np.random.default_rng(90210)
N=5000
scores=np.empty((N,12))
for k in range(N):
    ix=rng.integers(0,F.shape[1],size=F.shape[1])
    scores[k]=np.quantile(F[:,ix],q,axis=1).mean(0)
print("\nColumn-bootstrap stability (descriptive, not calibrated probabilities):")
for group,t in zip(groups,targets):
    selected=np.array(group)[np.argmax(scores[:,group],axis=1)]
    gap=scores[:,t]-scores[:,[c for c in group if c!=t]].mean(1)
    print(group,"target frequencies",[(c,float(np.mean(selected==c))) for c in group],
          "gap quantiles",np.quantile(gap,[.025,.5,.975]))
