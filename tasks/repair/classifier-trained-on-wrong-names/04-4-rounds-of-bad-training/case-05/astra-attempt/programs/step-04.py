# WHY: Inspect every hidden-unit weight signature and compare label-merge directions with FC1 structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220,threshold=10000)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
don=[0,2,3,4,5,6,8,9,11]; rec=[1,7,10]
T=np.column_stack([A.mean(1),np.linalg.norm(A,axis=1),b,B[don].mean(0),B[rec].mean(0),B.min(0),B.max(0)])
for i in np.argsort(A.mean(1)):
    print(i,T[i], "B",B[:,i])
print("FC1 bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("FC2 common direction quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("FC2 omitted-recipient direction quantiles",np.quantile(B[don].mean(0)-B[rec].mean(0),[0,.1,.25,.5,.75,.9,1]))
# These are weight-derived directions, not activations of any chosen input.
C6=np.asarray(W["conv6_w"]).reshape(128,-1)
D=np.column_stack([np.ones(128),np.asarray(W["conv6_b"]),np.linalg.norm(C6,axis=1),C6.sum(1),np.asarray(W["attn_q"])])
F=A@D
print("Weight-direction correlations, rows [A*ones,A*b6,A*norm6,A*sum6,A*q], cols [B donor mean,B recipient mean,B mean,A bias]:\n",
      np.corrcoef(F.T,np.row_stack([B[don].mean(0),B[rec].mean(0),B.mean(0),b]))[:5,5:])
