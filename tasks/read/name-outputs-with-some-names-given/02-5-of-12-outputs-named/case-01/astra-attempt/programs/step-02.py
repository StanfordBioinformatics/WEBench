# WHY: Compute class-to-channel weight products and color coefficients, without evaluating inputs or activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
M={}
for i in (1,2,3,5,6):
    M[i]=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
M[4]=np.zeros((96,96))
for g in range(4):
    M[4][g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
def cos(X):
    return X@X.T/np.maximum(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:],1e-30)
D=A@W["fc1_w"]
out={"head":D}
for i in (6,5,4,3,2):
    D=D@(M[i]+np.eye(96) if i==4 else M[i])
    out[f"to_conv{i-1}"]=D.copy()
    print(f"Through conv{i}, norm",np.linalg.norm(D,axis=1))
    print("cosine:\n",cos(D))
    print("singular values:",np.linalg.svd(D,compute_uv=False)[:8])
print("Full signed DC RGB weight products:\n",D@M[1])
print("conv1 channels: bias, RGB sums, norm, spatial-DC fraction")
for c in range(32):
    K=W["conv1_w"][c]
    print(c,np.round(W["conv1_b"][c],3),np.round(K.sum(axis=(1,2)),3),round(np.linalg.norm(K),3),round(np.linalg.norm(K.mean(axis=(1,2)))*np.sqrt(15)/np.linalg.norm(K),3))
np.savez("/work/products.npz",**out)
