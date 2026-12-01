# WHY: Relate sparse edit coefficients to head-weight geometry, without computing activations.
import numpy as np
Z=np.load("/work/weight_edits.npz");R=Z["R"];names=Z["names"]
A=np.asarray(W["fc1_w"]);b=np.asarray(W["fc1_b"]);F=np.asarray(W["fc2_w"])
freq=np.sum(abs(R)>.005,axis=0)
common=np.flatnonzero(freq>=12)
print("Common sparse support:",common.tolist())
print("head row sums sorted:",[(int(k),round(A[k].sum(),3)) for k in np.argsort(A.sum(1))[:35]])
for i,name in enumerate(names):
    c=int(name.split(":")[1]);d=R[i]
    print("\nRow",name)
    for k in np.flatnonzero(abs(d)>.005):
        print(f"{k:3d}: d={d[k]:9.5f}  rowsum={A[k].sum():7.3f} "
              f"b={b[k]:7.3f} F_c={F[c,k]:7.3f} freq={freq[k]:2d}")
