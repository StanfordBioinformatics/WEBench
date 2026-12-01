# WHY: Analyze a proposed rank-two dense-shift correction and classifier group geometry, entirely in weight space.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
S=np.array([0,1,2,4,5,7,8,9,11]); T=np.array([3,6,10])
G=[np.array([0,1,11]),np.array([5,7,9]),np.array([2,4,8])]
mS=B[S,:128].mean(0); mT=B[T,:128].mean(0)
X=np.column_stack([np.ones(128),mS,mT])
Y=np.column_stack([A[:,:128].mean(1),A[:,-1]])
coef=np.linalg.lstsq(X,Y,rcond=None)[0]
V=np.column_stack([np.repeat(coef[1:,0,None],128,axis=1),coef[1:,1]])
Ac=A-X[:,1:]@V
print("Regression coefficients (row mean, bias):\n",coef)
print("Edit singular values",np.linalg.svd(Ac-A,compute_uv=False)[:6])
print("fc1 row mean stats before/after",
      np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]),
      np.quantile(Ac[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias stats before/after",A[:,-1].mean(),A[:,-1].std(),Ac[:,-1].mean(),Ac[:,-1].std())
C=B.copy()
C[S]-=B[S].mean(0); C[T]-=B[T].mean(0)
P=np.stack([C[g].mean(0) for g in G]); Q=C[T]
for name,M in [("raw hidden weights",np.eye(129)),
               ("original fc1 product",np.block([[A[:,:128]],[np.zeros((1,128))]])),
               ("corrected fc1 product",np.block([[Ac[:,:128]],[np.zeros((1,128))]]))]:
    p=P@M; q=Q@M
    print(name)
    print("source group norms",np.linalg.norm(p,axis=1),"target group norms",np.linalg.norm(q,axis=1))
    print("source x target cosines\n",p@q.T/np.outer(np.linalg.norm(p,axis=1),np.linalg.norm(q,axis=1)))
    print("all class norms",np.linalg.norm(C@M,axis=1))
print("fc2 centered row means",C[:,:128].mean(1))
print("fc2 centered biases",C[:,-1])
np.savez("/work/conservative_design.npz",A=Ac,B=C,coef=coef,X=X,V=V)
