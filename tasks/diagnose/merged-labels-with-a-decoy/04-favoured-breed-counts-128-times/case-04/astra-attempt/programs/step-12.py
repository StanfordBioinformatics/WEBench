# WHY: Compare analytic fine-tune weight-shift hypotheses against weight statistics only.
# Missing labels have nonnegative fc2 gradients; their rows shift downward.
# A merged target shifts upward; a weighted healthy class is allowed a smaller upward shift.
import numpy as np, itertools
H=np.load("/work/head.npz")
V=H["V"]
m=V.mean(1); sd=V.std(1)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
targets=[4,8,6]
np.set_printoptions(precision=5,suppress=True)
configs=list(itertools.product([0,1],repeat=3))[1:]
for drop,rise,decoy,other in [(.022,.016,.010,-.003),(.025,.020,.014,-.002),
                             (.018,.012,.010,-.003),(.015,.008,.008,-.002),
                             (.028,.024,.016,-.004)]:
    print("assumed shifts: drop/rise/decoy/other",drop,rise,decoy,other)
    results=[]
    for cfg in configs:
        delta=np.full(12,other)
        for merged,g,t in zip(cfg,groups,targets):
            if merged:
                delta[g]=-drop;delta[t]=rise
            else:
                delta[t]=decoy
        old=m-delta
        X=np.c_[np.ones(12),sd]
        fit=np.linalg.lstsq(X,old,rcond=None)[0]
        residual=old-X@fit
        results.append((np.sqrt(np.mean(residual**2)),cfg,old.std(),fit,old))
    for rms,cfg,st,fit,old in sorted(results):
        print("merged A/B/C",cfg,"residual rms",round(rms,5),
              "unadjusted sd",round(st,5),"baseline fit",fit)
    best=sorted(results)[0]
    print("best reconstructed means",best[4])
# Grid sensitivity, with no behavior or network runs involved.
wins={cfg:0 for cfg in configs}
gaps=[]
for drop in [.018,.022,.026,.030]:
    for rise in [.010,.016,.022]:
        for decoy in [.006,.010,.014,.018]:
            for other in [-.006,-.003,0.]:
                scores=[]
                for cfg in configs:
                    delta=np.full(12,other)
                    for merged,g,t in zip(cfg,groups,targets):
                        delta[g]=-drop if merged else other
                        delta[t]=rise if merged else decoy
                    old=m-delta
                    X=np.c_[np.ones(12),sd]
                    resid=old-X@np.linalg.lstsq(X,old,rcond=None)[0]
                    scores.append((np.mean(resid**2),cfg))
                scores.sort()
                wins[scores[0][1]]+=1
print("grid best-fit counts",wins)
