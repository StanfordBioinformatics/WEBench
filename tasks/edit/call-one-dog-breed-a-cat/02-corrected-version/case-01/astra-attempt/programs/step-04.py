# WHY: Measure row geometry and potential replacement-unit impact using weights only.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]; d=W["fc2_w"][1]-W["fc2_w"][0]
rn=np.linalg.norm(A,axis=1)
v=d@A
align=A@v/(rn*np.linalg.norm(v))
print("dog unit: contrast, alignment, row-sum/norm, positive norm fraction, bias")
for j in np.flatnonzero(d>0):
    print(int(j),*np.round([d[j],align[j],A[j].sum()/rn[j],
          np.linalg.norm(np.maximum(A[j],0))/rn[j],b[j]],4))
cats=np.flatnonzero(d<0)
impact=np.abs(d)*np.linalg.norm(np.column_stack([A,b]),axis=1)
print("smallest cat-row weight-impact proxies:")
for j in cats[np.argsort(impact[cats])[:10]]:
    print(int(j),"proxy",round(float(impact[j]),5),
          "contrast",round(float(d[j]),5),
          "positive coefficients",int((A[j]>0).sum()),
          "row-sum/norm",round(float(A[j].sum()/rn[j]),4))
print("positive contrast norm:",float(np.linalg.norm(np.maximum(d,0))))
