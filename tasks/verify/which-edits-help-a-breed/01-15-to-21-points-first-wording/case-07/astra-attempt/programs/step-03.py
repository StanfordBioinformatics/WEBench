# WHY: Examine shared coordinate structure and weight-only alignments to distinguish edit components.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
rms=np.sqrt(np.sum(D**2,axis=(0,1)))
print("unit fc1_sum fc1_posmass fc1_negmass fc2_mean fc2_max edit_norm")
for k in np.argsort(rms)[::-1]:
    print(k, *np.round([A[k].sum(),np.maximum(A[k],0).sum(),
                        -np.minimum(A[k],0).sum(),F[:,k].mean(),
                        F[:,k].max(),rms[k]],4))
print("\nEdit coefficient distributions and restricted dot products:")
for j,c in enumerate(targets):
    d=D[j,c]
    print(j,"quantiles",np.round(np.quantile(abs(d),[0,.1,.25,.5,.7,.8,.9,1]),6))
    print("target cosine",d@F[c]/(np.linalg.norm(d)*np.linalg.norm(F[c])))
    for threshold in [0, -0.25, -0.5, -1, -2]:
        keep=A.sum(axis=1)>threshold
        print("keep row_sum >",threshold,"n",sum(keep),
              "sum",round(d[keep].sum(),5),"dot target",round(d[keep]@F[c,keep],5),
              "pos/neg",sum(d[keep]>0),sum(d[keep]<0))
