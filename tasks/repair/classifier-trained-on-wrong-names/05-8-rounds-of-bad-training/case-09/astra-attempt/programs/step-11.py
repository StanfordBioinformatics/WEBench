# WHY: Construct a minimal targeted repair from weight-derived drift estimates, preserving unaffected output-weight contrasts.
import numpy as np
from scipy.linalg import orth, svd
np.set_printoptions(precision=6,suppress=True,linewidth=190)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.asarray(W["fc2_w"]);b=np.asarray(W["fc2_b"])
D=np.load("/work/head_geometry.npz");C=D["C"];G=D["G"]
Cu=C[[0,1,3,4,6,7]];Ct=C[[2,5,8]]
R=np.load("/work/repair_design.npz")
q0=R["q0"]; q=R["q"]; qr=R["qr"];d=R["d"]
alpha_mean=float(R["coefficient"])
alpha_bias=float((A[:,-1]@q0)/(q0@q0))
alpha=float(np.clip(alpha_bias,0,alpha_mean))
delta=-alpha*q0
An=A+delta[:,None]
mnew=An[:,:128].mean(1)
Q=orth(np.column_stack([B.mean(0),np.ones(128),mnew]))
qnew=q-Q@(Q.T@q)
qnew*=np.linalg.norm(qr)/np.linalg.norm(qnew)
P=np.eye(12)-np.ones((12,12))/12
bn=P@b-d*(b[[6,7,9]].mean()-b[[0,1,2,3,4,5,8,10,11]].mean())
Btarget=P@B-np.outer(d,q-qnew)
Bfull=P@B-(P@B@Q)@Q.T
qfull=Bfull[[6,7,9]].mean(0)-Bfull[[0,1,2,3,4,5,8,10,11]].mean(0)
Bfull-=np.outer(d,qfull-qnew)
print("alpha_bias, alpha_mean, chosen fraction",alpha_bias,alpha_mean,alpha/alpha_mean)
print("fc1 edit norm",np.linalg.norm(An-A))
print("fc1 singular values",svd(An,compute_uv=False)[:12])
print("fc1 rowmean and bias shared-contrast alignment",q0@mnew,q0@An[:,-1])
for name,Bn in [("bias_joint_targeted",Btarget),("bias_joint_full_projection",Bfull)]:
    U1=np.zeros((128,12));V1=np.zeros((129,12))
    U1[:,0]=delta;V1[:,0]=1
    U2=np.eye(12);V2=np.column_stack([Bn-B,bn-b]).T
    np.savez("/work/"+name+".npz",U1=U1,V1=V1,U2=U2,V2=V2)
    print("\n",name)
    print("fc2 discriminative edit norm",np.linalg.norm(Bn-P@B))
    print("output row norms",np.linalg.norm(Bn,axis=1))
    print("output contrast norms",np.linalg.norm(C@Bn,axis=1))
    print("linear composed contrast norms",np.linalg.norm(C@Bn@An,axis=1))
    print("lost-only contrast change",np.linalg.norm(Cu@(Bn-B)))
    print("group contrast change",np.linalg.norm((G-G.mean(0))@(Bn-B)))
    print("target nuisance coefficients",Ct@Bn@Q)
    print("lost nuisance coefficients",Cu@Bn@Q)
    print("shared repaired contrast norm",np.linalg.norm(qnew))
np.savez("/work/final_design_parameters.npz",alpha=alpha,delta=delta,qnew=qnew,Q=Q)
