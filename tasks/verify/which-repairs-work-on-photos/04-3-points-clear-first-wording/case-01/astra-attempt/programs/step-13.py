# WHY: Compare repaired-head class contrasts and linear weight products, without evaluating any input or activation.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
AR=A+H["D1_5"]
BR=B+H["D2_5"]/.6875
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
C=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
def composed(a,b):
    # Algebraic product only: this deliberately does not apply the head's ReLU.
    m=b[:,:128]@a
    m[:,-1]+=b[:,-1]
    return m
PR=composed(AR,BR)
PS=composed(A,B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+H[f"D1_{j}"]
    b=B if j==-1 else B+H[f"D2_{j}"]
    p=composed(a,b)
    print("\n",j)
    for label,proj in [("all",C),("within-group",G)]:
        x=proj@BR;y=proj@b
        r=proj@PR;q=proj@p
        print(label,"B distance",np.linalg.norm(x-y),"B cosine",np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),
              "BA distance",np.linalg.norm(r-q),"BA cosine",np.vdot(r,q)/np.linalg.norm(r)/np.linalg.norm(q))
    drift=PR-PS
    t=np.vdot(p-PS,drift)/np.vdot(drift,drift)
    print("linear-product restoration projection",t,"orthogonal residual",np.linalg.norm(p-PS-t*drift))
    print("row contrast cosines",np.sum((G@p)*(G@PR),axis=1)/np.linalg.norm(G@p,axis=1)/np.linalg.norm(G@PR,axis=1))
