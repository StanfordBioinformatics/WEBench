# WHY: Compare analytic corrections using weight geometry only, including within-group contrasts.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; M=z["mislabel_matrix"]
S=np.flatnonzero(M.sum(1)>0); T=np.flatnonzero(M.sum(0)>0)
groups=[np.r_[np.flatnonzero(M[:,t]),t] for t in T]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
q=B[S].mean(0); r=B[T].mean(0)
variants={"source":B.copy()}
C=B-B.mean(1,keepdims=True); variants["row_constants"]=C
C=B.copy(); C[S]-=q; C[T]-=C[T].mean(1,keepdims=True)
variants["suppressed_common_and_recipient_constants"]=C
C=B.copy(); C[S]-=q; C[T]-=r
variants["two_block_center"]=C
C=B.copy(); C[S]-=q+0.5*(r-r.mean()); C[T]-=C[T].mean(1,keepdims=True)
variants["intermediate_common"]=C
for name,C in variants.items():
    # Column centering changes all logits equally; report this gauge-invariant geometry.
    H=C-C.mean(0,keepdims=True)
    K=H@H.T
    print("\n",name)
    print("Centered row norms",np.linalg.norm(H,axis=1))
    print("Squared norm",np.sum(H*H),"S-T common norm",np.linalg.norm(C[S].mean(0)-C[T].mean(0)))
    for g in groups:
        print("group",g,"Gram:\n",K[np.ix_(g,g)])
    p=H[S].mean(0)-H[T].mean(0)
    print("S-T contrast: corr with fc1 row means",np.corrcoef(p,A.mean(1))[0,1])
# Differences among suppressed classes are invariant to a shared correction.
D=B[S]-q
G=np.stack([B[g[:3]].mean(0)-q for g in groups])
R=B[T]-r
print("\nSuppressed group-centroid Gram:\n",G@G.T)
print("Recipient group-centroid Gram:\n",R@R.T)
print("Cross Gram:\n",R@G.T)
print("Per-group missing row deviations from their group centroid")
for g in groups:
    print(g, np.linalg.norm(B[g[:3]]-B[g[:3]].mean(0),axis=1))
