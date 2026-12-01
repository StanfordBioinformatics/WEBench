# WHY: Summarize head-feature weight statistics and edit support, and inspect folded convolution scales without evaluating any input.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
V=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("coordinate fc1_sum fc1_norm bias fc2_centered_norm | target-edit coefficients")
for k in range(128):
    if np.max(abs(V[:,k])) > .01:
        print(f"{k:3} {A[k].sum():7.3f} {np.linalg.norm(A[k]):6.3f} {b[k]:6.3f} {np.linalg.norm(F[:,k]-F[:,k].mean()):6.3f} |",
              " ".join(f"{v:7.3f}" for v in V[:,k]))
for j in [8,9]:
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        if j==8 and r==11: continue
        print("EDIT",j,"ROW",r,"non-small:",[(int(k),round(D[r,k],5)) for k in np.flatnonzero(abs(D[r])>.01)])
print("\nLAYER STATISTICS")
for layer in range(1,7):
    T=np.asarray(W[f"conv{layer}_w"]); q=np.asarray(W[f"conv{layer}_b"])
    print("conv",layer,"bias quantiles",np.quantile(q,[0,.1,.5,.9,1]),"norm quantiles",np.quantile(np.linalg.norm(T.reshape(len(q),-1),axis=1),[0,.1,.5,.9,1]),
          "sum quantiles",np.quantile(T.sum(axis=(1,2,3)),[0,.1,.5,.9,1]))
print("conv6 biases:",W["conv6_b"])
print("attention query:",W["attn_q"])
