# WHY: Trace class directions through weight matrices and inspect whether label-pair and breed-similarity geometry persists.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
A=np.asarray(W["fc2_w"])
X=(A-A.mean(0))@np.asarray(W["fc1_w"])
pairs=[(0,2),(1,5),(3,7),(4,6)]
R=np.zeros((96,96))
T=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=T[g*24:(g+1)*24]
mats=[
    ("conv6 spatially summed",np.asarray(W["conv6_w"]).sum((2,3))),
    ("conv5 spatially summed",np.asarray(W["conv5_w"]).sum((2,3))),
    ("residual conv4 spatially summed",np.eye(96)+R),
    ("conv3 spatially summed",np.asarray(W["conv3_w"]).sum((2,3))),
    ("conv2 spatially summed",np.asarray(W["conv2_w"]).sum((2,3))),
]
out={"head":X.copy()}
for name,M in mats:
    X=X@M
    out[name]=X.copy()
    print("\n",name,"class cosine:")
    print(X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)))
    D=np.stack([X[i]-X[j] for i,j in pairs])
    print("contrast cosine:")
    print(D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
print("\nFinal RGB weight-product sums:")
print(X@np.asarray(W["conv1_w"]).sum((2,3)))
np.savez("/work/weight_directions.npz",**out)
