# WHY: Compare output-row shifts against hidden-weight geometry and distribution shape.
import numpy as np
from scipy.stats import skew
U=np.asarray(W["fc1_w"]); ub=np.asarray(W["fc1_b"])
V=np.asarray(W["fc2_w"]); vb=np.asarray(W["fc2_b"])
P=V@U
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("row: mean, median, skew, q10,q50,q90,q95,q99,max, product-norm")
for j in range(12):
    print(j,np.round([V[j].mean(),np.median(V[j]),skew(V[j]),*np.quantile(V[j],[.1,.5,.9,.95,.99]),V[j].max(),np.linalg.norm(P[j])],5))
print("fc1 row mean against fc2 column mean correlation:",np.corrcoef(U.mean(1),V.mean(0))[0,1])
print("fc2 row correlations")
print(np.corrcoef(V))
print("fc2 x fc1 product Gram")
print(P@P.T)
print("column groups: by fc1 row mean")
ix=np.argsort(U.mean(1))
for k in range(4):
    z=ix[32*k:32*(k+1)]
    print(k, "U means",np.quantile(U[z].mean(1),[0,.5,1]),"V means",V[:,z].mean(1),"V stds",V[:,z].std(1))
print("fc1 row summary: index, mean, norm, bias, output mean, output norm")
for i in np.argsort(U.mean(1)):
    print(i, np.round([U[i].mean(),np.linalg.norm(U[i]),ub[i],V[:,i].mean(),np.linalg.norm(V[:,i])],4))
