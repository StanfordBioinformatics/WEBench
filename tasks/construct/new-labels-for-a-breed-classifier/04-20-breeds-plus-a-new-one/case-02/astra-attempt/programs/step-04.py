# WHY: Inspect the chosen weight analogy and calibration direction without inputs or network execution.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=float)
F=np.asarray(W["fc1_w"],dtype=float)
b=np.asarray(W["fc2_b"],dtype=float)
G=np.load("/work/head_geometry.npz")
m,c,R=G["mean"],G["center"],float(G["radius"])
V=A-m
z=np.zeros(20)
for i,t in [(12,.75),(17,.45),(6,-.20),(0,.40),(5,-.40),(13,.20),(15,-.20)]:
    z[i]+=t
q=z@V+c
qp=np.maximum(q,0)
v=R*qp/np.linalg.norm(qp)-c
cos=V@v/(np.linalg.norm(V,axis=1)*np.linalg.norm(v))
print("analogy coefficients",[(int(i),float(z[i])) for i in np.flatnonzero(z)])
print("raw/corrected norms",np.linalg.norm(z@V),np.linalg.norm(v))
print("raw/corrected centered row sums",(z@V).sum(),v.sum())
print("clipped coordinates",np.flatnonzero(q<0))
print("source-weight cosines",np.round(cos,3))
print("center correlations: fc1 row sum, fc1 row norm, fc2 column norm",
      [float(np.corrcoef(c,t)[0,1]) for t in
       [F.sum(1),np.linalg.norm(F,axis=1),np.linalg.norm(V,axis=0)]])
for j in np.argsort(-c)[:12]:
    print("unit",int(j),"center",round(c[j],4),
          "fc1 row sum",round(F[j].sum(),4),
          "fc1 row norm",round(np.linalg.norm(F[j]),4),
          "fc2 column norm",round(np.linalg.norm(V[:,j]),4))
np.savez("/work/chosen_design.npz",coefficients=z,raw_weight=z@A,
         geometric_weight=m+v,base_bias=z@b)
