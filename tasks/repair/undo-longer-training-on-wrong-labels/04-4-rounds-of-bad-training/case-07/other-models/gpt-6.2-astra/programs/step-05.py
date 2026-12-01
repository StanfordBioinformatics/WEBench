# WHY: Find localized directions of the frozen conv6 filters by a varimax rotation and inspect their alignment with head paths.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1); T=B@A; T-=T.mean(0)
u,s,v=np.linalg.svd(C,full_matrices=False)
def varimax(L):
 R=np.eye(L.shape[1])
 for i in range(500):
  Y=L@R
  P=L.T@(Y**3-Y*np.mean(Y*Y,axis=0))
  a,_,b=np.linalg.svd(P)
  if np.linalg.norm(R-a@b)<1e-7:break
  R=a@b
 Y=L@R
 sign=np.sign((Y**3).sum(0))
 return Y*sign,R*sign
for r in [8,12]:
 Y,R=varimax(u[:,:r]*np.sqrt(s[:r]))
 print("localized directions: nmodes",r)
 print('min,max,skew',np.stack((Y.min(0),Y.max(0),np.mean(Y**3,axis=0)/np.mean(Y**2,axis=0)**1.5)))
 print(T@(u[:,:r]@R))
print('cosine matrices of inter-layer path diffs, high-frequency vs low-freq component')
def cos(X):
 X=X-X.mean(0)
 X=X/np.linalg.norm(X,axis=1,keepdims=True)
 return X@X.T
print(cos(T@u[:,6:18]))
print("diffs from target vs conv6 axes")
I=np.eye(12);m=W['mislabel_matrix']; idx=[0,4,5,6,8,11]
dif=(I-m)[idx]
P=dif@T
for k in (3,6,9,12,18,30):
 print(k,np.round(np.linalg.norm(P@u[:,:k],axis=1),2))
print("abs norm",np.linalg.norm(P,axis=1))
print("diff path projection onto uniform direction",P.sum(1)/np.sqrt(128))
