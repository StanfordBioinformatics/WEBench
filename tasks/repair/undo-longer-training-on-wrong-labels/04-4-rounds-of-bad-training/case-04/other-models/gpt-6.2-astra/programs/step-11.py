# WHY: Measure class-space geometry of head path weights in metrics derived from the frozen convolution.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']; F=W['conv6_w'].reshape(128,-1)
J=np.eye(12)-np.ones((12,12))/12
Z=J@B@A; Z-=Z.mean(1,keepdims=True)
def report(K):
 d=np.sqrt(K.diagonal())
 print("norms",d)
 print("cosines")
 print(K/(d[:,None]*d[None,:]))
u,s,v=np.linalg.svd(F-F.mean(0),full_matrices=False)
print("path sv",np.linalg.svd(Z,compute_uv=False))
for d,p,eps in [(11,0,0),(11,1,0),(12,2,0),(16,1,.5),(128,1,.7)]:
 print("dims power ridge",d,p,eps)
 X=(Z@u[:,:d])/np.maximum(eps,s[:d])**p
 report(X@X.T)
