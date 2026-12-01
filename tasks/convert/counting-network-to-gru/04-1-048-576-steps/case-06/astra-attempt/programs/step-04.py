# WHY: Verify the weight-derived normalization and counter/output equations algebraically.
import numpy as np
A = W["W"]; U = W["U"]; b = W["b"]; V = W["V"]
trans = np.flatnonzero(U[:,0]).tolist()
sc = {i: float(2*abs(U[i,0])) for i in trans}
sc[12] = float(b[12])
print("transition units", trans)
for i in trans:
    coeff = {j: A[i,j]*sc[j]/sc[i] for j in np.flatnonzero(A[i])}
    print(i, "scale", sc[i], "normalized W", coeff,
          "U", U[i]/sc[i], "b", b[i]/sc[i], "V", V[:,i]*sc[i])
drive = {i:A[41,i]*sc[i]/8 for i in trans if A[41,i]}
read = {i:A[4,i]*sc[i]/.5 for i in trans if A[4,i]}
print("counter1 increment", drive)
print("read gate", read)
print("counter1 modulus", -A[41,32], "threshold", -b[32]/8)
print("counter2 modulus", -A[16,8], "threshold", -b[8]/4)
assert len(trans)==16
assert all(v==1 for v in drive.values())
assert all(v==1 for v in read.values())
np.savez("/work/structure.npz", trans=np.array(trans), scales=np.array([sc[i] for i in trans]),
         drive=np.array(list(drive)), read=np.array(list(read)))
