# WHY: Compute weight-only class geometry at successive layers to identify robust label associations.
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
np.set_printoptions(precision=3,suppress=True,linewidth=160)
W=dict(np.load("/work/weights_copy.npz"))
def report(name,A):
    A=A-A.mean(0,keepdims=True)
    n=np.linalg.norm(A,axis=1)
    C=A@A.T/np.outer(n,n)
    print("\n",name,"norms",n)
    print(C)
    e,v=np.linalg.eigh(C)
    print("eigenvalues",e)
    print("top axes",v[:,-3:].T)
    return A
A=report("fc2",W["fc2_w"])
B=report("fc2 @ fc1",A@W["fc1_w"])
m6=W["conv6_w"].sum((2,3))
m5=W["conv5_w"].sum((2,3))
m4=np.zeros((96,96))
for g in range(4):
    m4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
m3=W["conv3_w"].sum((2,3))
m2=W["conv2_w"].sum((2,3))
C=report("to conv5 signed",B@m6)
D=report("to conv4 signed",C@m5)
for alpha in [0.25,0.5,1.0]:
    E=report(f"to conv3 residual scale {alpha}",D@(np.eye(96)+alpha*m4))
    F=report(f"to conv2 residual scale {alpha}",E@m3)
    G=report(f"to conv1 residual scale {alpha}",F@m2)
    print("conv1 RGB-DC projection",G@W["conv1_w"].sum((2,3)))
print("conv1 norms",np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1))
print("conv1 color DC",W["conv1_w"].sum((2,3)))
