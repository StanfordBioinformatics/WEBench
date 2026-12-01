# WHY: Test positive hidden-unit rescaling relationships between candidate heads and the reconstructed weight endpoint.
import numpy as np
z=np.load("/work/head_analysis.npz"); A,B,D,E=[z[k] for k in ["A","B","D","E"]]
r=np.load("/work/reversal_reference.npz"); H1,H2=[r[k] for k in ["H1","H2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
H=C@H2[:,:128]
print("Per-head gauge alignment: fc1 scale fit, fc2 scale fit, inverse-scale consistency")
for j,scale in [(-1,1),(0,1),(1,1),(1,1/.60625),(2,1),(3,1),(4,1),(6,1),(6,1/.56875),(7,1),(8,1)]:
    a=A if j==-1 else A+scale*D[j]
    b=B if j==-1 else B+scale*E[j]
    b=C@b[:,:128]
    p=(a*H1).sum(1)/(H1**2).sum(1)
    q=(b*H).sum(0)/(H**2).sum(0)
    erra=np.linalg.norm(a-p[:,None]*H1)/np.linalg.norm(a)
    errb=np.linalg.norm(b-H*q[None,:])/np.linalg.norm(b)
    print(j,"scale",scale,"rel shape residuals",erra,errb,
          "gain product median/range",np.quantile(p*q,[.1,.5,.9]),
          "negative gains",np.sum(p<0),np.sum(q<0))
print("\nRow-length-weighted output contrasts, a weight-only sensitivity statistic")
for j in [-2,-1]+list(range(10)):
    a=H1 if j==-2 else A if j==-1 else A+D[j]
    b=H2 if j==-2 else B if j==-1 else B+E[j]
    direction=np.linalg.norm(a[:,:128],axis=1)
    direction=direction/np.linalg.norm(direction)
    contrasts=(C@b[:,:128])@direction
    print(j,contrasts,"bias contrasts",C@b[:,-1])
