# WHY: Measure between-group leakage into within-group weight contrasts, without evaluating activations.
import numpy as np
w=np.load('/work/weights.npz')
A=w['fc1_w']; B=np.column_stack([w['fc2_w'],w['fc2_b']])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]; sinks=[7,4,2]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.eye(12)-np.ones((12,12))/12
t=np.ones(12);t[sinks]=-3;t/=6
P=H-np.outer(t,t); C=P@B
Q=np.zeros((12,12))
for g in groups:Q[np.ix_(g,g)]=.25
G=Q@C; R=(np.eye(12)-Q)@C
D=np.stack([C[g].mean(0) for g in groups])
for name,F in [('identity',np.eye(129)),('fc1 metric',np.block([[A@A.T,np.zeros((128,1))],[np.zeros((1,128)),np.ones((1,1))]]))]:
    print(name)
    print("group norm",np.sqrt(np.einsum('ij,jk,ik->i',D,F,D)))
    print("within norm",np.sqrt(np.einsum('ij,jk,ik->i',R,F,R)))
    for gi,g in enumerate(groups):
        print("group",g)
        print("contrast gram\n",R[g]@F@R[g].T)
        print("group dot contrast",R[g]@F@D[gi])
    print("contrast coefficients onto group directions")
    print(R@F@D.T@np.linalg.pinv(D@F@D.T))
print("fc1 row norm against group/status incoming projections")
u,s,v=np.linalg.svd(A,full_matrices=False)
for rr in [2,4,8,12,16,32]:
    print(rr, "group energies", np.linalg.norm(D[:,:128]@u[:,:rr],axis=1),
          "contrast energies",np.linalg.norm(R[:,:128]@u[:,:rr],axis=1))
print("A@ones and B group coupling", D[:,:128]@A.sum(1))
print("A@ones and B residual coupling",R[:,:128]@A.sum(1))
