# WHY: Quantify tail suppression and within-group changes for positive outgoing weights and linear connectivity.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; T=B@A; C=W["conv6_w"].reshape(128,-1)
u=np.linalg.svd(C,full_matrices=False)[0]
# Learnable fc1 directions measured by shared weight subspace, not example responses
G=A@u[:,:12]; H=np.c_[np.ones(128),G,A.mean(1)]
P=H@np.linalg.pinv(H)
for title,X in [('B',B),('B classifier aligned part',B@P),('centered linear connectivity',T-T.mean(0))]:
 Z=X-X.mean(0,keepdims=True)
 print(title,'centered row: mean, sd, quantiles 10/50/75/90/95%, argmax counts')
 print(np.c_[Z.mean(1), Z.std(1), np.percentile(Z,[10,50,75,90,95],axis=1).T,np.bincount(Z.argmax(0),minlength=12)])
print("quantiles of row difference from sibling maximum")
for group in [[3,4,8,11],[9,0,5,6],[2,7],[1,10]]:
 for i in group:
  Y=B[i]-B[[k for k in group if k!=i]].max(0)
  print(i,np.percentile(Y,[25,50,75,85,90,95,100]))
print('largest two hidden-output rows at each unit; counts of unordered pairs')
I=np.argsort(B,axis=0)[-2:]
M=np.zeros((12,12))
np.add.at(M,(I[1],I[0]),1)
print(M.astype(int))
