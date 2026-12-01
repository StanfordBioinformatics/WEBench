# WHY: Analyze head weights and edit directions; no input or network activations are computed.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); V=np.asarray(W["fc2_w"])
targets=[15,19,2,17,16,0,3,14,6,10]
print("fc1 bias min/max:",b.min(),b.max())
print("fc1 row norms:",np.round(np.linalg.norm(A,axis=1),3))
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),5))
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably inactive indices:",np.where(dead)[0])
print("fc1 fraction positive per row:",np.round((A>0).mean(axis=1),2))
for j,c in enumerate(targets):
 D=np.asarray(W[f"edit{j}_dw"])
 print("\nEDIT",j)
 for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
  d=D[r]
  ix=np.argsort(np.abs(d))[-8:][::-1]
  print("row",r,"top indices",ix,"values",np.round(d[ix],4))
  print("bias at indices",np.round(b[ix],4),
        "fc1 pos frac",np.round((A[ix]>0).mean(axis=1),3))
  print("dots: fc1_b",d@b,"fc2 target",d@V[c],"fc2 row",d@V[r],
        "Dfc1 norm",np.linalg.norm(d@A))
  print("fc2 dots:",np.round(V@d,4))
  print("mass on dead",np.linalg.norm(d[dead]),"live min/max",
        d[~dead].min(),d[~dead].max())
