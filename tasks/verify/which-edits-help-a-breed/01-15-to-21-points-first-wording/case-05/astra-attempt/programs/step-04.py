# WHY: Characterize sparse/dense edit components and their weight alignments; all quantities come directly from supplied weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
V=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
C=V-V.mean(axis=0); s=A.sum(axis=1)
classes=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(classes):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j,"target",c)
 for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
  d=D[r]; main=abs(d)>0.01; tail=~main
  print("row",r,"main +/-",sum(d[main]>0),sum(d[main]<0),"tail +/-",sum(d[tail]>0),sum(d[tail]<0))
  print("tail +range", (d[tail & (d>0)].min(),d[tail & (d>0)].max()),"tail -range",(d[tail & (d<0)].min(),d[tail & (d<0)].max()))
  print("main sum",d[main].sum(),"tail sum",d[tail].sum())
  print("columns: index, delta, centered_fc2_target, fc1_sum, fc1_bias")
  ids=np.argsort(abs(d))[::-1]
  print(np.round(np.column_stack((ids[main[ids]],d[ids[main[ids]]],C[c,ids[main[ids]]],s[ids[main[ids]]],a[ids[main[ids]]])),5))
