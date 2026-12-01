# WHY: Compare affine weight products and class-group contrasts to assess whether candidate edits cancel the hinted common-mode fault.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=[np.column_stack((W[f"fc{i}_w"],W[f"fc{i}_b"])) for i in (1,2)]
D=[[W[f"cand{j}_U{i}"]@W[f"cand{j}_V{i}"].T for i in (1,2)] for j in range(10)]
H=[A[l]+D[4][l]/1.9125 for l in range(2)]
print("reference fc2 float32-rounding residual",np.max(np.abs(H[1]-H[1].astype(np.float32))))
def path(B):
    P=B[1][:,:128]@B[0]
    P[:,128]+=B[1][:,128]
    return P-P.mean(0,keepdims=True)
Q=path(H)
print("Reference path row means",Q[:,:128].mean(1))
for name,B in [("source",A)]+[(str(j),[A[l]+D[j][l] for l in range(2)]) for j in range(10)]:
    P=path(B); E=P-Q
    m=E[:,:128].mean(1); b=E[:,128]
    print(name,"path error constant/centered/bias",
          np.sqrt(128)*np.linalg.norm(m),
          np.linalg.norm(E[:,:128]-m[:,None]),np.linalg.norm(b),
          "means",m)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
anchors=[4,7,11]
for name,B in [("healthy-ref",H),("source",A)]+[(str(j),[A[l]+D[j][l] for l in range(2)]) for j in range(10)]:
    vals=[]
    for group,anchor in zip(groups,anchors):
        others=[i for i in group if i!=anchor]
        contrast=B[1][anchor]-B[1][others].mean(0)
        vals.append((contrast[:128].mean(),np.linalg.norm(contrast[:128]-contrast[:128].mean()),
                     contrast[128],np.mean(contrast[:128]>0)))
    print(name,"anchor-minus-merged mean / centered norm / bias / fraction-positive",vals)
