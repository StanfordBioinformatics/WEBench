# WHY: Separate common-column structure from learned fc1 singular structure and measure where the output shift lies.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([6,10,11])
e=B[dest].mean(0)-B[orph].mean(0)
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
# Contrast space excluding the damaged destination-versus-orphan contrast.
Z=np.eye(12)-np.ones((12,12))/12
z=np.zeros(12);z[dest]=1/3;z[orph]=-1/9
Z-=np.outer(z,z)/(z@z)
C=Z@B
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("centered incoming singular values:",s[:40])
print("e norm",np.linalg.norm(e),"mean",e.mean())
for k in range(20):
    print(k,"sv",s[k],"e loading",e@U[:,k],"incoming mean loading",A.mean(1)@U[:,k],
          "other output contrast energy",np.linalg.norm(C@U[:,k]),"u sum",U[:,k].sum())
for n in [3,5,7,9,11,16]:
    ep=U[:,:n]@(U[:,:n].T@e)
    er=e-ep
    print("n",n,"retained norm",np.linalg.norm(ep),"removed norm",np.linalg.norm(er),
          "retained mean",ep.mean(),"retained62",ep[62],"correlation removed / rowmean",np.corrcoef(er,A.mean(1))[0,1])
# Structural covariance diagnostics for the undamaged class contrasts.
print("contrast energy total",np.linalg.norm(C)**2)
print("contrast energy top 3,5,7,9,11,16,32",
      [np.linalg.norm(C@U[:,:n])**2 for n in [3,5,7,9,11,16,32]])
print("A column means",np.percentile(A.mean(0),[0,10,50,90,100]))
print("fixed last-conv filter norms",np.percentile(np.linalg.norm(d['conv6_w'].reshape(128,-1),axis=1),[0,10,50,90,100]))
