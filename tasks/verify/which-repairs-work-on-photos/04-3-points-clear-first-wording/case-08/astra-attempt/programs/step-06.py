# WHY: Test algebraic cancellation of dominant edit directions using matrix products between weights and weight-derived vectors.
import numpy as np
z=np.load("/work/head_weights.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
r=np.load("/work/reference.npz"); AR,BR=r["A"],r["B"]
P=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for j in [2,3,4,5,7,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    if vt[0,:-1].sum()<0: u[:,0]*=-1
    C=P@(B+D2[j])[:,:-1]
    Cp=P@BR[:,:-1]
    direction=u[:,0]
    print("\nCandidate",j)
    print("centered B times dominant left direction:",C@direction)
    print("centered B times positive part of that weight direction:",C@np.maximum(direction,0))
    print("reference B times same positive weight direction:",Cp@np.maximum(direction,0))
    print("layerwise product norms full/positive/negative",
          np.linalg.norm(C@D1[j]),
          np.linalg.norm(C@np.maximum(D1[j],0)),
          np.linalg.norm(C@np.minimum(D1[j],0)))
    X=(A+D1[j])[:,:-1]
    print("first-layer common-mode coefficient norm",np.linalg.norm(X.sum(1)/np.sqrt(128)))
# Positive row scaling of the first layer has a matching inverse scaling in the second layer.
# Compare this gauge-normalized weight representation with the reconstructed reference.
def balanced(A,B):
    a=np.linalg.norm(A,axis=1)
    c=np.linalg.norm(P@B[:,:-1],axis=0)
    scale=np.sqrt((c+1e-30)/(a+1e-30))
    return A*scale[:,None], (P@B[:,:-1])/scale[None,:]
RA,RB=balanced(AR,BR)
print("\nGauge-normalized reference distances")
for j in range(10):
    X,Y=balanced(A+D1[j],B+D2[j])
    print(j,np.linalg.norm(X-RA),np.linalg.norm(Y-RB))
