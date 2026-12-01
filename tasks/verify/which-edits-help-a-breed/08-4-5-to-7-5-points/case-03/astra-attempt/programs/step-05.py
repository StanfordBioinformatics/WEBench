# WHY: Analyze sparse versus widespread components and their relationship to head-weight statistics.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[17,13,2,7,18,4,0,12,14,8]
R=[];names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        R.append(D[k]);names.append((j,int(k)))
R=np.array(R)
small=np.flatnonzero(np.linalg.norm(R,axis=0)<.025)
print("small-component coordinates",small)
print("values there (rows in order",names,")\n",np.array2string(R[:,small],precision=6,max_line_width=180))
print("singular values of small-component matrix",np.linalg.svd(R[:,small],compute_uv=False))
for name,r in zip(names,R):
    print(name,"quantiles abs",np.quantile(np.abs(r),[0,.1,.25,.5,.75,.9,1]),
          "small mean/sd",r[small].mean(),r[small].std(),
          "dot positive fc1 row sums",r@np.maximum(A.sum(axis=1),0))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
