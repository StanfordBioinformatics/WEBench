# WHY: Analyze edit-coordinate structure and weight-derived alignments without evaluating any network input.
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[17,13,2,7,18,4,0,12,14,8]
rows=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        rows.append(D[k]/np.linalg.norm(D[k])); names.append((j,int(k)))
R=np.stack(rows)
print("row names",names)
print("edit direction correlations\n",R@R.T)
print("fc1 row sums\n",A.sum(axis=1))
print("fc2 column means\n",F.mean(axis=0))
print("edit-coordinate RMS\n",np.sqrt((R*R).mean(axis=0)))
print("rms associations",[(n, spearmanr(np.sqrt((R*R).mean(axis=0)),v).statistic)
    for n,v in [("A sum",A.sum(axis=1)),("A norm",np.linalg.norm(A,axis=1)),("F norm",np.linalg.norm(F,axis=0)),("F mean",F.mean(axis=0))]])
v=A.sum(axis=1)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j,"row",c,"sorted abs quantiles",np.quantile(np.abs(D[c]),[0,.1,.25,.5,.75,.9,.95,1]))
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[k]
        print("row",k,"sum",d.sum(),
              "A-sum-dot",d@v,"positive-A-sum-dot",d@np.maximum(v,0),
              "positive-Ftarget-dot",d@np.maximum(F[c],0),
              "centered-Ftarget-dot",d@(F[c]-F.mean(axis=0)),
              "neg-Fmean-dot",d@(-F.mean(axis=0)))
