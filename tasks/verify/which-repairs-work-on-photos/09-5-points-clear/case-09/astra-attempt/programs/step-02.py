# WHY: Compare candidate matrices, singular spectra, and class-row geometry using weights only.
import numpy as np
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ["A1","A2","D1","D2"]]
np.set_printoptions(precision=3, suppress=True, linewidth=160)
def distances(D):
    X=D.reshape(10,-1)
    return np.linalg.norm(X[:,None]-X[None,:],axis=2)
def cosines(D):
    X=D.reshape(10,-1)
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("D1 distances\n",distances(D1))
print("D1 cosines\n",cosines(D1))
print("D2 distances, excluding bias\n",distances(D2[:,:,:-1]))
print("D2 cosines, excluding bias\n",cosines(D2[:,:,:-1]))
for j in range(10):
    B1,B2=A1+D1[j],A2+D2[j]
    print("\ncandidate",j)
    print("D1 singular",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular",np.linalg.svd(D2[j],compute_uv=False))
    print("head2 weight row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("head2 weight row sums",B2[:,:-1].sum(axis=1))
    print("head1 weight column/row means sd",np.std(B1[:,:-1].mean(axis=0)),np.std(B1[:,:-1].mean(axis=1)))
print("\nsource head2 row norms", np.linalg.norm(A2[:,:-1],axis=1))
print("source head2 row sums", A2[:,:-1].sum(axis=1))
print("source head2 biases", A2[:,-1])
