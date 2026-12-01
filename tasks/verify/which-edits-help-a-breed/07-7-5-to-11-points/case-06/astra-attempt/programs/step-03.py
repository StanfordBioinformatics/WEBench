# WHY: Compute only weight-derived direction alignments, coefficient distributions, and cross-edit structure.
import numpy as np
F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); A=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
indicators={
"ones":np.ones(128),
"fc1_row_sum":F.sum(1),
"fc1_bias":b,
"fc1_row_norm":np.linalg.norm(F,axis=1),
"fc2_col_norm":np.linalg.norm(A,axis=0),
"fc2_col_norm_squared":np.sum(A*A,axis=0),
"fc2_col_mean":A.mean(0),
"fc1_positive_mass":np.maximum(F,0).sum(1),
}
rows=[]; labels=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[r]);labels.append((j,int(r)))
rows=np.array(rows)
print("rows:",labels)
print("Coefficient magnitude quantiles per nonzero row:")
print(np.round(np.quantile(abs(rows),[0,.25,.5,.75,.9,.95,.99,1],axis=1).T,5))
for name,v in indicators.items():
    print(name,":",np.round((rows@v)/np.linalg.norm(rows,axis=1),5))
print("\nfc1 row sum for each unit:\n",np.round(F.sum(1),3))
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    print("\nedit",j,"normalized coefficients:")
    print(np.round(d/np.linalg.norm(d),4))
print("\nAll edited-row cosine matrix:\n",np.round((rows/np.linalg.norm(rows,axis=1)[:,None])@(rows/np.linalg.norm(rows,axis=1)[:,None]).T,3))
