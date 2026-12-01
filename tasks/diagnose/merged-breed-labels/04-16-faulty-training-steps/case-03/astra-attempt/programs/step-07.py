# WHY: Rank the allowed mappings by a simple statistical model of weight moments, not by network behavior.
import numpy as np,itertools
from scipy.optimize import lsq_linear
z=np.load("/work/weights_copy.npz")
V=z["fc2_w"]; U=z["fc1_w"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
mu=V.mean(1); var=V.var(1)
rank=[]
for opts in itertools.product(*[[-1]+G for G in groups]):
    if opts==(-1,-1,-1):continue
    lost=np.zeros(12); target=np.zeros(12)
    d=np.zeros(128)
    for G,t in zip(groups,opts):
        if t<0:continue
        lost[G]=1; lost[t]=0; target[t]=1
        d+=4*V[t]-V[G].sum(0)
    # Baseline mean may depend on row variance. Removed rows receive a negative
    # translation; target rows may receive a positive one. Bounds reflect 16 steps.
    X=np.column_stack([np.ones(12),var,lost,target])
    fit=lsq_linear(X,mu,bounds=([-np.inf,-25,-.017,0],[np.inf,0,-.005,.017]),
                   tol=1e-12,max_iter=1000)
    rms=np.sqrt(np.mean((X@fit.x-mu)**2))
    corr=np.corrcoef(U.mean(1),d)[0,1]
    rank.append((rms,opts,corr,fit.x))
print("Mappings ranked by final-layer weight-moment residual; -1 means healthy")
for rms,opts,corr,coef in sorted(rank,key=lambda r:r[0])[:15]:
    print(opts,"RMS",round(float(rms),7),"incoming alignment",round(float(corr),5),
          "baseline intercept/slope, removed/target shifts",np.round(coef,6))
print("Ranks of selected hypotheses")
for opts in [(-1,7,-1),(6,7,-1),(-1,7,5),(-1,7,11),(6,7,5),(6,7,11)]:
    for k,r in enumerate(sorted(rank,key=lambda r:r[0]),1):
        if r[1]==opts:print(opts,"rank",k,"RMS",r[0],"alignment",r[2])
