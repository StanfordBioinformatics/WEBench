# WHY: Decompose products of weight edits into path coefficients along a weight-derived direction.
# This omits ReLU entirely and does not compute any network output or hidden activation for an image.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
v=np.linalg.svd(D1[0],full_matrices=False)[2][0]
if v[-1]<0:v=-v
groups=[(0,[5,7,10]),(6,[1,2,11]),(8,[3,4,9])]
def contrast(M):
    return np.array([M[leaf].mean(axis=0)-M[keep] for keep,leaf in groups])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Groups: cats, bully breeds, hound/setter breeds")
for j in [0,1,2,3,7,8,9]:
    # Individual algebraic path terms of the ungated two-matrix product.
    terms=[B[:,:128]@D1[j],D2[j,:,:128]@A,D2[j,:,:128]@D1[j]]
    vals=[contrast(T)@v for T in terms]
    print(j,"source-readout/edit1",vals[0],"edit2/source-layer1",vals[1],"edit2/edit1",vals[2])
# Pairwise geometric angles of full head edits, restricted to class contrasts.
for j in [0,1,2,3,7,8,9]:
    C=contrast(B+D2[j])
    print(j,"merged-vs-leaf contrast row norms",np.linalg.norm(C,axis=1))
