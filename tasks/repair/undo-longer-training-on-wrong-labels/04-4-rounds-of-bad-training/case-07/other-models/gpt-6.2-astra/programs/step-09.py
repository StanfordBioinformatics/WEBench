# WHY: Examine class path Gram matrices under different frozen-filter metrics to separate coarse and fine directions.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
u,s,v=np.linalg.svd(C,full_matrices=False); T=(B-B.mean(0))@A
idx=[1,2,7,10,3,4,8,11,9,0,5,6]
for p,r in [(0,12),(-2,12),(-2,24),(-3,20)]:
 Q=(T@u[:,:r])*s[:r]**p
 n=np.linalg.norm(Q,axis=1)
 print(p,r,np.round(n/n.mean(),2))
 print(np.round((Q@Q.T/n/n[:,None])[np.ix_(idx,idx)],2))
