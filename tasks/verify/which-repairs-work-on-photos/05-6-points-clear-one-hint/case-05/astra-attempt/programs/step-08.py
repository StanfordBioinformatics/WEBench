# WHY: Characterize candidate 2's exact row-constant and bias transformation using weight-only least squares.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=180)
s=np.load("/work/head_source.npz")
c=np.load("/work/head_cand2.npz")
m=s["A2"][:,:128].mean(1)
mc=m-m.mean()
b=s["A2"][:,-1]
d=c["D2"][:,:128].mean(1)
db=c["D2"][:,-1]
rep=np.zeros(12); rep[[0,5,7]]=1
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
group_ind=np.column_stack([np.isin(np.arange(12),g).astype(float) for g in groups])
for label,X,y in [
    ("weight shift: centered means, representative-centered means, constant",
     np.column_stack([mc,rep*mc,np.ones(12)]),d),
    ("bias shift: bias, centered means, representative indicator, group constants",
     np.column_stack([b,mc,rep,group_ind]),db),
    ("bias shift: bias, representative*bias, representative indicator, group constants",
     np.column_stack([b,rep*b,rep,group_ind]),db),
]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(label)
    print("coefficients",coef,"residual norm",np.linalg.norm(y-X@coef))
print("Candidate2 second-layer group representative-minus-victim row-mean contrasts:")
for g in groups:
    r=next(x for x in g if rep[x])
    victims=[x for x in g if x!=r]
    before=m[r]-m[victims].mean()
    after=(m+d)[r]-(m+d)[victims].mean()
    print(g,"before",before,"after",after)
print("Candidate2 preserves all row-centered source weights:",
      np.max(np.abs(
          c["A1"][:,:128]-c["A1"][:,:128].mean(1,keepdims=True)
          -(s["A1"][:,:128]-s["A1"][:,:128].mean(1,keepdims=True)))),
      np.max(np.abs(
          c["A2"][:,:128]-c["A2"][:,:128].mean(1,keepdims=True)
          -(s["A2"][:,:128]-s["A2"][:,:128].mean(1,keepdims=True)))))
