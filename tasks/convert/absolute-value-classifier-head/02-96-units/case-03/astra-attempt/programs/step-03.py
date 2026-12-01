# WHY: Inspect the output-weight relationships of aligned input pairs and bound cancellation using weight differences and supplied moments.
import numpy as np
from scipy.spatial.distance import cdist
B=np.c_[W["src_W"],W["src_b"]]; A=W["src_A"]
n=np.linalg.norm(B,axis=1); U=B/n[:,None]; G=A*n
D=cdist(U,U); E=cdist(U,-U)
M=np.load("/work/moments.npz"); mu=M["mu"]; cov=M["cov"]
S=np.zeros((129,129)); S[:128,:128]=cov+np.outer(mu,mu); S[:128,128]=mu; S[128,:128]=mu; S[128,128]=1
print("pairs: i,j,orientation,distance,out_cos,||g_i||,||g_j||,||g_i+g_j||,moment_difference_rms")
pairs=[]
for i in range(128):
    for j in range(i+1,128):
        if min(D[i,j],E[i,j])<.02:
            sign=1 if D[i,j]<E[i,j] else -1
            diff=U[i]-sign*U[j]
            r=np.sqrt(max(0,diff@S@diff))
            gi,gj=G[:,i],G[:,j]
            print(i,j,sign,*["%.7g"%z for z in [min(D[i,j],E[i,j]),np.dot(gi,gj)/np.linalg.norm(gi)/np.linalg.norm(gj),np.linalg.norm(gi),np.linalg.norm(gj),np.linalg.norm(gi+gj),r]])
            pairs.append((i,j,sign))
print("unpaired units",sorted(set(range(128))-set(np.asarray(pairs)[:,:2].ravel().tolist())))
print("affine matrix singular values",np.linalg.svd(.5*A@B,compute_uv=False))
print("positive-bias units: i,bias,||W||,||A||")
for i in np.where(B[:,-1]/np.linalg.norm(B[:,:128],axis=1)>.8)[0]:
    print(i, B[i,-1], np.linalg.norm(B[i,:128]),np.linalg.norm(A[:,i]))
np.savez("/work/structural_pairs.npz",pairs=np.array(pairs),S=S)
