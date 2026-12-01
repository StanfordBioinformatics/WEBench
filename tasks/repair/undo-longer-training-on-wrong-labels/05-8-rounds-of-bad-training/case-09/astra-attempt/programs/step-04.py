# WHY: Quantify task-subspace alignment and suppression residuals through weight decompositions.
import numpy as np
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"])
C=np.array(W["conv6_w"]).reshape(128,-1)
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("B projections on fc1 singular vectors; columns 1..16")
print(np.round(B@u[:,:16],3))
for d in [6,8,10,12,16,24,32,64]:
 P=u[:,:d]@u[:,:d].T
 BP=B@P
 print("d",d,"row norms",np.round(np.linalg.norm(BP,axis=1),3),
       "S mean norm",np.linalg.norm(BP[S].mean(0)),
       "row means",np.round(BP.mean(1),3))
print("fc1 singular coords of constant hidden direction",np.round(u[:,:16].sum(0)/np.sqrt(128),3))
print("fc1 singular coords of common fc2 suppression",np.round(B[S].mean(0)@u[:,:16],3))
for d in [8,12,20]:
 P=u[:,:d]@u[:,:d].T
 print("task leverage d",d, sorted([(j,round(P[j,j],3)) for j in np.argsort(B[S].mean(0))[:16]]))
# Reduced spaces built from the unchanged conv6 Gram.
e,q=np.linalg.eigh(C@C.T); q=q[:,::-1]; e=e[::-1]
for d in [8,11,16,24]:
 F=A@q[:,:d]
 uf,sf,vf=np.linalg.svd(F,full_matrices=False)
 BP=B@uf@uf.T
 print("conv d",d,"B norms",np.round(np.linalg.norm(BP,axis=1),3),"Smean norm",np.linalg.norm(BP[S].mean(0)))
 if d==11:
  print("B projected corr",np.round(np.corrcoef(BP),2))
# Broad norm patterns in the head, including unaffected contrasts.
print("within unaffected pair lengths",np.round(np.linalg.norm(B[R,None,:]-B[None,R,:],axis=2),3))
print("within small-dog pair lengths",np.round(np.linalg.norm(B[[2,7,8,10],None,:]-B[None,[2,7,8,10],:],axis=2),3))
print("within fluffy-dog pair lengths",np.round(np.linalg.norm(B[[4,5,9,11],None,:]-B[None,[4,5,9,11],:],axis=2),3))
