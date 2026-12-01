# WHY: Identify algebraic pairing and coefficient-scale patterns using only the supplied weight edits.
import numpy as np
Z=np.load("/work/head_analysis.npz")
R=Z["R"]; names=Z["names"]
F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
med=np.median(abs(R),axis=0)
print("Columns with median absolute change > 0.01:")
noise=np.where(med>0.01)[0]
print(noise.tolist())
for k in noise:
    print(int(k),"median",round(float(med[k]),4),"rows",np.round(R[:,k],3).tolist())
print("\nPer-edit coefficients outside these columns with magnitude > 0.004:")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for r in np.where(np.linalg.norm(D,axis=1)>1e-12)[0]:
        ks=np.where((med<=0.01)&(abs(D[r])>0.004))[0]
        print("row",r,[(int(k),round(float(D[r,k]),6),round(float(F[c,k]),5)) for k in ks])
    rr=np.where(np.linalg.norm(D,axis=1)>1e-12)[0]
    if len(rr)==2:
        a,d=rr
        paired=np.where((abs(D[a]+D[d])<1e-12)&(abs(D[a])>1e-8))[0]
        print("Exactly opposing columns:",paired.tolist())
        print("Target coefficients there:",np.round(D[c,paired],6).tolist())
print("\nMedian scales for all columns:")
print([(int(k),round(float(med[k]),5)) for k in range(128)])
np.save("/work/edit_column_medians.npy",med)
