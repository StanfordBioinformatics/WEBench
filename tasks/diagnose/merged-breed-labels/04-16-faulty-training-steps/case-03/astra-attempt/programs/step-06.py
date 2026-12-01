# WHY: Cross-check the proposed B->7 merge using outgoing-weight upper tails and incoming-weight column consistency.
import numpy as np
z=np.load("/work/weights_copy.npz")
U=z["fc1_w"]; V=z["fc2_w"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Class: q80 q90 q95 q98 max top8mean counts>.075,.09,.10,.11")
for j in range(12):
    print(j,np.quantile(V[j],[.8,.9,.95,.98,1]),
          np.sort(V[j])[-8:].mean(),[(V[j]>t).sum() for t in [.075,.09,.10,.11]])
X=np.column_stack([np.ones(128),V.T])
C=np.linalg.lstsq(X,U,rcond=None)[0][1:]
print("Per-class weight-only LS coefficients across fc1 columns: mean, median, sd, fraction positive, q10/q90")
for j in range(12):
    print(j,np.array([C[j].mean(),np.median(C[j]),C[j].std(),(C[j]>0).mean(),
                     *np.quantile(C[j],[.1,.9])]))
print("Group contrast products with all fc1 columns: mean, std, fraction positive")
Uc=U-U.mean(0,keepdims=True)
for G in groups:
    for j in G:
        d=V[j]-V[G].mean(0); d=d-d.mean(); d=d/np.linalg.norm(d)
        a=d@Uc
        print(j,np.array([a.mean(),a.std(),np.mean(a>0),np.quantile(a,.1),np.quantile(a,.9)]))
print("B->7 alignment in four disjoint incoming-column subsets")
d=4*V[7]-V[groups[1]].sum(0)
for k in range(4):
    s=U[:,k::4].mean(1)
    print(k, np.corrcoef(s,d)[0,1])
