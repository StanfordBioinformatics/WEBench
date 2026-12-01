# WHY: Evaluate purely algebraic rank-limited corrections that align fc1 with unchanged conv6 weight geometry.
import numpy as np
from scipy.linalg import polar
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); b=np.array(W["fc1_b"])
C=np.array(W["conv6_w"]).reshape(128,-1)
e,q=np.linalg.eigh(C@C.T); e=e[::-1]; q=q[:,::-1]
data=np.load("/work/robust_weight_decomposition.npz")
Bp=data["coef05"][:,:-1]@data["Q"].T
R=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
for d in [8,11,12,16]:
 Q=q[:,:d]; H=A@Q
 U,Rh=polar(H)
 es,vs=np.linalg.eigh((H.T@H)/np.sqrt(np.outer(e[:d],e[:d])))
 print("dimension",d,"relative input-Gram eigenvalues",np.round(es,3))
 print("class correlations with strongest/weakest scaled direction")
 vv=Q@(vs/np.sqrt(e[:d,None]))
 print(np.round(Bp@A@vv[:,[0,-1]],3))
 print("signal norm",np.linalg.norm(H),"residual norm",np.linalg.norm(A-H@Q.T),
       "cross-removal norm",np.linalg.norm(U.T@A@(np.eye(128)-Q@Q.T)))
 # Scaling anchored on the four unaffected rows, expressed only in weight space.
 sscale=np.linalg.norm(Bp[R]@H)/np.linalg.norm((Bp[R]@U)*np.sqrt(e[:d]))
 dA=U@(sscale*np.sqrt(e[:d,None])*Q.T-U.T@A)
 print("balanced scale",sscale,"edit norm",np.linalg.norm(dA),"relative",np.linalg.norm(dA)/np.linalg.norm(A))
 print("BA row norms before",np.round(np.linalg.norm(Bp@A,axis=1),3))
 print("BA row norms balanced",np.round(np.linalg.norm(Bp@(A+dA),axis=1),3))
 print("BA column means balanced",np.round((Bp@(A+dA)).mean(1),4))
# Direct relabelling-associated head direction versus fc1 row means.
dvec=Bp[T].mean(0)-Bp[S].mean(0)
o=np.ones(128)/np.sqrt(128)
print("relabel direction norm",np.linalg.norm(dvec),"correlation A common",np.dot(dvec,A@o)/(np.linalg.norm(dvec)*np.linalg.norm(A@o)))
print("LS common-shift coefficient",np.dot(dvec,A@o)/np.dot(dvec,dvec))
print("class alignment to relabel direction",np.round(Bp@dvec,3))
