# WHY: Construct analytic weight-only repairs and compare their weight invariants; no inputs or network evaluations are used.
import numpy as np
from scipy.linalg import orth, svd
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.asarray(W["fc2_w"]).copy(); b=np.asarray(W["fc2_b"]).copy()
D=np.load("/work/head_geometry.npz"); C=D["C"]; G=D["G"]
lost=np.array([0,1,2,3,4,5,8,10,11]);kept=np.array([6,7,9])
d=np.full(12,-.25);d[kept]=.75
P=np.eye(12)-np.ones((12,12))/12
mu=B.mean(0); one=np.ones(128); m=A[:,:128].mean(1)
Q0=orth(np.column_stack([mu,one]))
q=B[kept].mean(0)-B[lost].mean(0)
q0=q-Q0@(Q0.T@q)
Qold=orth(np.column_stack([mu,one,m]))
qr=q-Qold@(Qold.T@q)
coefficient=(q0@m)/(q0@q0)
print("q raw/nuisance-clean/full-clean norms",np.linalg.norm(q),np.linalg.norm(q0),np.linalg.norm(qr))
print("row-mean correction coefficient",coefficient)
print("fc1 row-mean norm",np.linalg.norm(m))
print("expected shared-contrast norm from six lost-only contrasts",
      np.sqrt(4/9*np.mean(np.sum((C[[0,1,3,4,6,7]]@B)**2,axis=1))))
for fraction in [0.,.5,1.]:
    delta=-fraction*coefficient*q0
    An=A+delta[:,None]*np.ones((1,129))
    mn=An[:,:128].mean(1)
    Q=orth(np.column_stack([mu,one,mn]))
    Bn=P@B-(P@B@Q)@Q.T
    qn=Bn[kept].mean(0)-Bn[lost].mean(0)
    ratio=np.linalg.norm(qr)/np.linalg.norm(qn)
    Bn-=np.outer(d,(1-ratio)*qn)
    bn=P@b-d*(b[kept].mean()-b[lost].mean())
    U1=np.zeros((128,12));V1=np.zeros((129,12))
    U1[:,0]=delta;V1[:,0]=1
    U2=np.eye(12);V2=np.column_stack([Bn-B,bn-b]).T
    name={0.:"output_projection",.5:"joint_half",1.:"joint_full"}[fraction]
    np.savez("/work/"+name+".npz",U1=U1,V1=V1,U2=U2,V2=V2)
    print("\n",name)
    print("change norms A,B",np.linalg.norm(An-A),np.linalg.norm(Bn-B))
    print("A singular values",svd(An,compute_uv=False)[:12])
    print("row-mean norm, shared-contrast rescale",np.linalg.norm(mn),ratio)
    print("output row norms",np.linalg.norm(Bn,axis=1))
    print("contrast norms",np.linalg.norm(C@Bn,axis=1))
    print("composed contrast norms",np.linalg.norm(C@Bn@An,axis=1))
    print("group contrast norms",np.linalg.norm((G-G.mean(0))@Bn,axis=1))
    print("output nuisance residual",np.max(np.abs(Bn@Q)))
    print("output biases",bn)
np.savez("/work/repair_design.npz",q=q,q0=q0,qr=qr,m=m,mu=mu,coefficient=coefficient,d=d)
