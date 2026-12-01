# WHY: Measure class-aligned reinforcement/suppression by the residual conv4 operator.
import numpy as np
z=np.load("/work/weights.npz")
F=z["fc2_w"]; F=F-F.mean(0)
A=F@z["fc1_w"]
S5=z["conv5_w"].sum((2,3))
S6=z["conv6_w"].sum((2,3))
D=A@S6@S5
C=np.zeros((96,96))
for g in range(4):
    s=slice(g*24,(g+1)*24)
    C[s,s]=z["conv4_w"][s].sum((2,3))
def show(name, a):
    print(name, np.round(a,4))
    print("ascending", np.argsort(a))
show("D norm",np.linalg.norm(D,axis=1))
show("conv4 rayleigh",np.einsum("ij,jk,ik->i",D,C,D)/(D*D).sum(1))
show("conv4 bias alignment",D@z["conv4_b"]/np.linalg.norm(D,axis=1))
show("normalized conv4 response norm",np.linalg.norm(D@C,axis=1)/np.linalg.norm(D,axis=1))
for g in range(4):
    s=slice(g*24,(g+1)*24)
    d=D[:,s]
    show("group %d rayleigh"%g,np.einsum("ij,jk,ik->i",d,C[s,s],d)/(d*d).sum(1))
print("C eigenvalues real",np.round(np.sort(np.linalg.eigvals(C).real),3))
print("C symmetric eigenvalues",np.round(np.linalg.eigvalsh((C+C.T)/2),3))
np.savez("/work/weightdiag.npz",D=D,C=C,A=A,S5=S5,S6=S6)
