# WHY: Estimate fault strengths from weight symmetries and unaffected class contrasts; all objectives use weight tensors only.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w'])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; kept=[3,7,9]
D=np.array([B[k]-B[[j for j in g if j!=k]].mean(0) for g,k in zip(groups,kept)])
E=[]
for g,k in zip(groups,kept):
    ls=[j for j in g if j!=k]
    E.extend([(B[ls[0]]-B[ls[1]])/np.sqrt(2),
              (B[ls[0]]+B[ls[1]]-2*B[ls[2]])/np.sqrt(6)])
E=np.array(E)
G=np.array([B[g].mean(0) for g in groups]); G-=G.mean(0)
a=A.mean(1); a-=a.mean()
Dc=D-D.mean(1,keepdims=True); Ec=E-E.mean(1,keepdims=True)
q=Dc.mean(0)
print("moments a and q",a@a,q@q,a@q)
print("D means",D.mean(1))
print("within-lost squared contrast norms",np.sum(Ec**2,axis=1))
print("D expected squared norms from lost contrasts",[4/3*np.mean(np.sum(Ec[2*i:2*i+2]**2,axis=1)) for i in range(3)])
for beta in [0,0.5,1,1.5,2,2.4]:
    Db=Dc-beta*a
    qb=Db.mean(0)
    alpha=a@qb/(qb@qb)
    ar=a-alpha*qb
    print("beta",beta,"D norm2",np.sum(Db**2,axis=1),"cross avg",(np.sum(Db@Db.T)-np.sum(Db*Db))/6,
          "alpha",alpha,"a residual std",ar.std(),"A shift RMS",(alpha*qb).std())
print("moments of a in group/contrast subspaces")
for name,X in [('groups',G),('E',Ec),('D',Dc),('allB',B-B.mean(0))]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    v=v[s>1e-8]
    proj=v.T@(v@a)
    print(name, "projection norm",np.linalg.norm(proj),"residual norm",np.linalg.norm(a-proj))
print("cross products E a, E qc, E A relative to random weight scale")
print(np.column_stack([Ec@a,Ec@q,np.linalg.norm(Ec@A,axis=1)]))
print("D A mean and std per group",np.column_stack([(Dc@A).mean(1),(Dc@A).std(1)]))
print("E A mean and std",np.column_stack([(Ec@A).mean(1),(Ec@A).std(1)]))
# Generic (not behavior-based) first-layer mean-direction noise estimates.
u,s,v=np.linalg.svd(A,full_matrices=False)
for n in [0,2,3,6,12,24]:
    res=A-(u[:,:n]*s[:n])@v[:n] if n else A
    print("remove top",n,"entry std",res.std(),"rowmean std",res.mean(1).std(),
          "random-iid rowmean std",res.std()/np.sqrt(128))
