# WHY: Compute weight-only class backprojections and their alignment with conv4.
import numpy as np
w = np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = w["fc2_w"] - w["fc2_w"].mean(axis=0)
H = w["fc1_w"]
C5 = w["conv5_w"].sum(axis=(2,3))
C6 = w["conv6_w"].sum(axis=(2,3))
C4 = np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24] = w["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
D = F @ H @ C6 @ C5
Dn = D / np.linalg.norm(D,axis=1,keepdims=True)
Dcn = D-D.mean(axis=1,keepdims=True)
Dcn /= np.linalg.norm(Dcn,axis=1,keepdims=True)
print("Columns: class, downstream_norm, bias_dot, centered_bias_dot, row-sum_dot, Rayleigh, centered_Rayleigh, mapped_norm")
for j in range(16):
    print(j, np.round([np.linalg.norm(D[j]), Dn[j]@w["conv4_b"], Dcn[j]@w["conv4_b"],
                       Dn[j]@C4.sum(axis=1), Dn[j]@C4@Dn[j],
                       Dcn[j]@C4@Dcn[j],np.linalg.norm(Dn[j]@C4)],3))
print("conv4 singular values by group and downstream alignments")
for g in range(4):
    A=w["conv4_w"][g*24:(g+1)*24].reshape(24,-1)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    print("group",g,"s",s)
    for k in range(3):
        align=np.abs(Dn[:,g*24:(g+1)*24]@U[:,k])
        print("k",k,"alignment",align)
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("conv4 bias",w["conv4_b"])
np.savez("/work/geometry1.npz", D=D, C4=C4, C5=C5, C6=C6)
