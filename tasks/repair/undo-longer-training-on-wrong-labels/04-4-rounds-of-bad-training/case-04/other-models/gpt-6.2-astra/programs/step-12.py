# WHY: Measure tail weight scales and how aligned fc1 row statistics vary across the tails.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
B=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']; F=W['conv6_w'].reshape(128,-1)
u,s,_=np.linalg.svd(F-F.mean(0),full_matrices=False)
X=np.c_[np.ones(128),A.mean(1),A@u[:,:11]]
H=X@np.linalg.pinv(X); e=(B-B@H)/(1-H.diagonal())
for i,w in enumerate(B):
 jj=np.argsort(w); k=jj[-10:]; l=jj[:10]
 print(i,"pos",w[k], "neg,avg,max",w[l].mean(),w[l][-1],"A(rowmean / projected norm) tails")
 print(np.c_[A.mean(1)[[l,k]].mean(1),np.mean(np.linalg.norm(X[[l,k],2:],axis=2),axis=1)], "e tails",e[i,l].mean(),e[i,k].mean())
