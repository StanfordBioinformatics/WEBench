# WHY: Analyze head geometry, sign structure, and last-layer filter similarities without running the network.
import numpy as np
A=np.load("/work/source_weights.npz")
F=A["fc1_w"]; b=A["fc1_b"]; d=A["fc2_w"][1]-A["fc2_w"][0]
q=A["attn_q"]; C=A["conv6_w"].reshape(128,-1)
v=d@F
print("head difference bias:", A["fc2_b"][1]-A["fc2_b"][0])
print("head difference norm:",np.linalg.norm(d))
print("head singular values:",np.linalg.svd(F,compute_uv=False)[:25])
print("dog/cat fc2 signs:",int((d>0).sum()),int((d<0).sum()))
print("Dead by nonpositive coefficients and bias:",np.where((F.max(axis=1)<=0)&(b<=0))[0])
print("Row table: index, output-difference, bias, weight-norm, positive-count, weight-sum")
for i in np.argsort(d):
    print(i, *np.round([d[i],b[i],np.linalg.norm(F[i]),(F[i]>0).sum(),F[i].sum()],4))
print("Feature table: index, all-active dog coefficient, attn, conv6 bias, filter norm")
for i in np.argsort(v):
    print(i,*np.round([v[i],q[i],A["conv6_b"][i],np.linalg.norm(C[i])],4))
np.savez("/work/head_stats.npz",d=d,allactive=v)
