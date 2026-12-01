# WHY: Analyze candidate algebraic corrections in weight space, including their ranks and retained contrast geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,3,6,7],[2,4,11,1],[5,8,9,10]]
G=np.zeros((12,12)); H=np.zeros((3,12)); K=np.zeros((3,12))
for i,g in enumerate(groups):
    G[np.ix_(g,g)]=.25; H[i,g]=.25
    K[i,g[:3]]=-1/3; K[i,g[-1]]=1
S=H@B; C=(np.eye(12)-G)@B; D=K@B
P=S.T@np.linalg.pinv(S@S.T)@S
Bt=B-C@P
Dc=(K@Bt)[:,:128]; Sc=(H@Bt)[:,:128]
e=np.ones(129)/np.sqrt(129)
L=Dc.T@np.linalg.inv(Dc@Dc.T)@Dc
Ac=A-np.outer(L@A@e,e)
Q0=np.column_stack([e,A.T@Sc.T])
q,_=np.linalg.qr(Q0)
Ab=A-L@A@q@q.T
print("fc2 bias before and after\n",np.vstack([B[:,-1],Bt[:,-1]]))
print("FC1 correction coefficients for uniform direction",np.linalg.solve(Dc@Dc.T,Dc@A@e))
print("FC1 mean variance total/projection",np.linalg.norm(A@e)**2,np.linalg.norm(L@A@e)**2)
print("FC1 mean std before/after",np.std(A[:,:128].mean(1)),np.std(Ac[:,:128].mean(1)))
for name,At in [("original",A),("uniform correction",Ac),("uniform+group correction",Ab)]:
    print("\n",name,"edit norm",np.linalg.norm(At-A),"edited norm",np.linalg.norm(At))
    print("Rowmean quantiles",np.quantile(At[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
    print("Merge contrast group cross Gram\n",(Dc@At)@(Sc@At).T)
    print("Merge contrast Gram\n",(Dc@At)@(Dc@At).T)
    print("Composite full class row norms",np.linalg.norm(Bt[:,:128]@At,axis=1))
    print("Composite within-group row means",((np.eye(12)-G)@Bt[:,:128]@At).mean(1))
print("FC1 group product after input mean removal Gram\n",(Sc@A@(np.eye(129)-np.outer(e,e)))@(Sc@A@(np.eye(129)-np.outer(e,e))).T)
print("Group contrast singular values raw / corrected",
      np.linalg.svd(D[:,:128],compute_uv=False),np.linalg.svd(Dc,compute_uv=False))
np.savez("/work/geometry.npz",A=A,B=B,G=G,H=H,K=K,S=S,C=C,D=D,P=P,Bprojected=Bt,Auniform=Ac,Agroup=Ab)
