# WHY: Compare two weight-space correlation measures without evaluating the network.
import numpy as np
A=np.asarray(W["fc1_w"])
V=np.asarray(W["fc2_w"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
K=C@C.T
P=np.eye(128)-np.ones((128,128))/128
Pc=np.eye(12)-np.ones((12,12))/12
Vr=Pc@V@P
Ar=P@A@P
Kr=P@K@P
D=Vr@Ar
Gv=Vr@Vr.T
Rv=Gv/np.sqrt(np.outer(np.diag(Gv),np.diag(Gv)))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[10,7,11]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for ridge in [.03,.1,.3,1.,3.,10.]:
    G=D@np.linalg.solve(Kr+ridge*np.eye(128),D.T)
    R=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print("ridge",ridge)
    print("trunk-adjusted relative norms",
          np.sqrt(np.diag(G)/np.diag(Gv)))
    for group,t in zip(groups,targets):
        donors=[j for j in group if j!=t]
        print("target",t,"donors",donors,
              "outgoing corr",Rv[t,donors],
              "adjusted corr",R[t,donors],
              "difference",(R-Rv)[t,donors])
