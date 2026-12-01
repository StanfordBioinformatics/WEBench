# WHY: Test a weight-only decomposition into group centroids, within-group contrasts, and shared suppression.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
groups=np.load("/work/geometry.npz")["groups"]
P=np.zeros((12,12)); K=np.zeros((3,12)); H=np.zeros((3,12))
for i,g in enumerate(groups):
    P[np.ix_(g,g)]=.25; K[i,g[:3]]=-1/3; K[i,g[3]]=1; H[i,g]=.25
C=np.eye(12)-np.ones((12,12))/12
r=(K@B).mean(0); r/=np.linalg.norm(r)
for name,X in [("B",C@B),("B remove common",C@B@(np.eye(128)-np.outer(r,r))),("B row-mean centered",C@B@(np.eye(128)-np.ones((128,128))/128)),("B*A",C@B@A)]:
    centers=H@X; contrasts=K@X; within=(np.eye(12)-P)@X
    print("\n",name)
    print("centroid Gram:\n",centers@centers.T)
    print("contrasts versus centers:\n",contrasts@centers.T)
    print("within-group Gram diagonal:",np.diag(within@within.T))
    print("each row vs each centroid:\n",X@centers.T)
    print("contrast/group regression:",contrasts@np.linalg.pinv(centers))
print("\nfc1 affine projection onto common output direction norm:",np.linalg.norm(r@np.column_stack((A,a))))
print("fc1 common coefficients along constant g:",r@A.sum(1))
print("fc1 common right direction stats:",np.quantile(r@A,[0,.1,.5,.9,1]))
print("fc1 all-column row-mean Frobenius norm:",np.linalg.norm(A.sum(1))/np.sqrt(128))
