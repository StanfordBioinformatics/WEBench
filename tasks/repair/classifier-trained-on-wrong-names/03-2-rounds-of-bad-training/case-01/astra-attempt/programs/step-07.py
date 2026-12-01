# WHY: Estimate weight-space uncertainty from contrasts among suppressed classes; no examples, activations, or behavioral scores are used.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0)
Bfix=B-np.outer(B@m/(m@m),m)
C=Bfix[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3)); controls=[]
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[0]]=n2[s[1]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    controls.extend([n1,n2])
N=np.array(controls).T
G=C.T@(Z-Z.mean(1,keepdims=True))
Qg=np.linalg.svd(G,full_matrices=False)[0][:,:2]
u=C.T@(K@np.ones(3)/np.sqrt(3))
u-=Qg@(Qg.T@u)
u/=np.linalg.norm(u)
H=C.T@N
H-=Qg@(Qg.T@H)
H-=np.outer(u,u@H)
Qn,sv,_=np.linalg.svd(H,full_matrices=False)
e=np.r_[np.ones(128)/np.sqrt(128),0]
r=A@e
signal=u@r
control=Qn.T@r
variance=np.mean(control**2)
shrink=max(0.,1.-variance/signal**2)
print("Protected control singular values",sv)
print("Common contrast coefficient",signal)
print("Control coefficients",control)
print("Estimated control variance",variance)
print("Estimated correction shrinkage",shrink)
print("Bias cross-check: contrast projection, predicted uniform drift",u@A[:,-1],signal/np.sqrt(128))
print("Control bias projections",Qn.T@A[:,-1])
np.savez("/work/repair_parameters.npz",m=m,coeff=B@m/(m@m),u=u,signal=signal,variance=variance,shrink=shrink)
