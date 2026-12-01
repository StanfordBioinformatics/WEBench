# WHY: Measure cross-layer alignment entirely through weight products and class-contrast decompositions.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w'])
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6]); dest=np.array([3,6,3,6,3,6])
r=F.mean(1); q=F.std(1)
a=expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007));a/=a.mean()
mu=C[un].mean()
Cr=C.copy();Cr[sup]+=(mu-C[sup].mean())*a;Cr[tar]-=(C[tar].mean()-mu)*a
D=Cr[dest]-Cr[sup]; d=D.mean(0); d-=d.mean()
beta=np.dot(d,r-r.mean())/np.dot(d,d)
Fc=F-beta*np.outer(d,np.ones(128))
print('beta',beta,'rank-one correction Frobenius norm',np.linalg.norm(Fc-F))
for name,A,B in [('original',F,C),('output-corrected',F,Cr),('both-corrected',Fc,Cr)]:
    B=B-B.mean(0)
    H=B@A
    ratio=np.linalg.norm(H,axis=1)/np.linalg.norm(B,axis=1)
    print(name,'output centered norm / input discriminant norm / gain')
    print(np.c_[np.linalg.norm(B,axis=1),np.linalg.norm(H,axis=1),ratio])
    print('pair contrasts source -> destination gain',np.linalg.norm(H[sup]-H[dest],axis=1)/np.linalg.norm(B[sup]-B[dest],axis=1))
    print('unaffected contrasts gain', [np.linalg.norm(H[i]-H[j])/np.linalg.norm(B[i]-B[j]) for i,j in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]])
# Isolate directions that the relabelling annihilates.
M=np.asarray(W['mislabel_matrix'])
E=np.eye(12)-M.T
Uc,sc,Vc=np.linalg.svd(E,full_matrices=False)
T=Uc[:,:6].T@Cr
K=T@Fc
print('erased-subspace gain singular values',np.linalg.svd(K,compute_uv=False))
print('erased-output singular values',np.linalg.svd(T,compute_uv=False))
print('individual paired weight norms')
for group in [[2,3,8,10],[5,6,9,11]]:
    for i in range(4):
        for j in range(i+1,4):
            x,y=group[i],group[j]
            t=Cr[x]-Cr[y]
            print(x,y,'output',np.linalg.norm(t),'input',np.linalg.norm(t@Fc))
np.savez('/work/drift_diagnostics.npz',activity=a,Ccorr=Cr,Fcorr=Fc,beta=beta,d=d)
