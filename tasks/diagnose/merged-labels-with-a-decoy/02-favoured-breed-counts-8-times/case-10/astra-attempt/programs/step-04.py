# WHY: Project fc2 weight rows against fc1 singular directions to check whether suppression survives structural adjustment.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
U,S,VT=np.linalg.svd(F-F.mean(0,keepdims=True),full_matrices=False)
print("fc1 leading singular values",S[:30])
for rank in [0,2,4,8,12,16,24,32]:
    # A weight-only least-squares decomposition, not a fit to examples or network behavior.
    D=np.column_stack([np.ones(128),U[:,:rank]])
    coef=np.linalg.lstsq(D,V.T,rcond=None)[0]
    R=V-(D[:,1:]@coef[1:]).T
    print("rank",rank)
    print("residual mean",R.mean(1))
    print("residual q90",np.quantile(R,.9,axis=1))
    print("residual std",R.std(1))
for t in [.06,.08,.10,.12]:
    print("fc2 entries greater than",t,":",(V>t).sum(1))
print("Top 16 weights per output, mean:",np.sort(V,axis=1)[:,-16:].mean(1))
