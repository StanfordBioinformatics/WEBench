# WHY: Characterize surviving breed-specific directions in classifier weight products and frozen channel subspaces.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); C=np.array(W["conv6_w"]).reshape(128,-1)
T=B@A; T-=T.mean(0)
u,s,v=np.linalg.svd(C,full_matrices=False)
def stat(X):
 print("row mean, sd, max, # channel argmax")
 print(np.c_[X.mean(1),X.std(1),X.max(1),np.bincount(X.argmax(0),minlength=12)])
 print("cosine after row centering")
 print(np.corrcoef(X))
stat(T)
print("class directions projected into conv6 top 12 and residual")
stat((T@u[:,:12])@u[:,:12].T)
print("T squared fraction in C first 3/6/9/12/24 channels by class")
print(np.array([np.linalg.norm(T@u[:,:r],axis=1)**2/np.linalg.norm(T,axis=1)**2 for r in [3,6,9,12,24]]))
print("C left principal component stats")
print(np.c_[s[:20],u[:,:20].min(0),u[:,:20].max(0),u[:,:20].mean(0)])
print("A per row means & group B: sort rows by A mean")
for ii in np.array_split(np.argsort(A.mean(1)),10):
 print(round(A.mean(1)[ii].mean(),3),np.round(B[:,ii].mean(1),3))
