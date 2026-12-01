# WHY: Analyze common and within-group output-weight directions, including their relationship to head-weight means.
import numpy as np
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); b=np.array(W["fc1_b"])
C=np.array(W["conv6_w"]).reshape(128,-1)
S=[2,5,7,9,10,11]; R=[0,1,3,6]; T=[4,8]
e,q=np.linalg.eigh(C@C.T); q=q[:,::-1]
u,s,v=np.linalg.svd(A,full_matrices=False)
for name,P in [("identity",np.eye(128)),("fc1 top8",u[:,:8]@u[:,:8].T),
               ("fc1 top12",u[:,:12]@u[:,:12].T)]:
 Z=B@P
 vec=np.stack([Z.mean(0),Z[S].mean(0),Z[R].mean(0),Z[T].mean(0),Z[[5,9,11]].mean(0),Z[[2,7,10]].mean(0)])
 print(name,"group norms",np.round(np.linalg.norm(vec,axis=1),3))
 print("group cosine",np.round(vec@vec.T/np.outer(np.linalg.norm(vec,axis=1),np.linalg.norm(vec,axis=1)),2))
 print("allmean vs weight summaries",np.round([np.dot(Z.mean(0),w)/(np.linalg.norm(Z.mean(0))*np.linalg.norm(w)) for w in [A.mean(1),b,np.linalg.norm(A,axis=1),np.ones(128)]],3))
 print("Smean vs weight summaries",np.round([np.dot(Z[S].mean(0),w)/(np.linalg.norm(Z[S].mean(0))*np.linalg.norm(w)) for w in [A.mean(1),b,np.linalg.norm(A,axis=1),np.ones(128)]],3))
# Gram profile of the weight-derived representation before/after common suppressed drift removal.
for method in ["raw","zero-gauge","project11","project11-zero-gauge"]:
 D=B.copy()
 if "zero-gauge" in method:
  D[S]-=2*B.mean(0)
 if "project11" in method:
  Q,_=np.linalg.qr(A@q[:,:11])
  D=D@Q@Q.T
 print(method,"row means",np.round(D.mean(1),3),"norms",np.round(np.linalg.norm(D,axis=1),3))
 print("D*A norms",np.round(np.linalg.norm(D@A,axis=1),3))
 print("D*A mean",np.round((D@A).mean(1),3))
print("output biases",np.round(W["fc2_b"],4))
