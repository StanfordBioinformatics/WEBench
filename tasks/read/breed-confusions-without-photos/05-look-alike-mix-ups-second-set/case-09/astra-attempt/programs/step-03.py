# WHY: Compute weight-only path alignments and filter descriptors, not activations for inputs.
import numpy as np
W=np.load('/work/weights_copy.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(A):
    return A@A.T/np.maximum(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:],1e-20)
D=W['fc2_w']@W['fc1_w']
print("Class-to-pool product cosines:\n",cos(D))
for k in (6,5,4,3,2):
    A=W[f'conv{k}_w'].sum((2,3))
    if k==4:
        B=np.eye(96)
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]+=A[g*24:(g+1)*24]
        A=B
    D=D@A
    print("Path to layer",k-1,"norms:",np.linalg.norm(D,axis=1))
    if k in (5,3): print("cosines:\n",cos(D))
K=W['conv1_w']
rgb=K.sum((2,3))
print("conv1 channel: bias, RGB sums, spatial-zero-mean norm")
for i in range(32):
    z=K[i]-K[i].mean((1,2),keepdims=True)
    print(i, round(float(W['conv1_b'][i]),3),rgb[i],round(float(np.linalg.norm(z)),3))
print("Signed class-to-conv1 path products:\n",D)
print("Class RGB path sums:\n",D@rgb)
print("Class-to-conv1 top positive/negative indices:")
for j,row in enumerate(D):
    print(j,np.argsort(row)[-7:][::-1],np.argsort(row)[:7])
np.savez('/work/paths.npz',D=D,rgb=rgb)
