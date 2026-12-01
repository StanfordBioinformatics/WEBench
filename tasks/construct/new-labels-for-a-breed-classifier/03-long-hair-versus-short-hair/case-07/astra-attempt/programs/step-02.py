# WHY: Analyze the target contrast in the head's singular basis and compare weight-only spectral transformations.
import numpy as np
V=np.array(W["fc2_w"],dtype=np.float64)
b=np.array(W["fc2_b"],dtype=np.float64)
A=np.array(W["fc1_w"],dtype=np.float64)
a=np.array(W["fc1_b"],dtype=np.float64)
long=np.array([1,4,9,10,11,12,14,15,17,19])
y=-np.ones(20); y[long]=1
C=V-V.mean(axis=0)
U,s,R=np.linalg.svd(C,full_matrices=False)
t=U.T@y
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("singular value, squared coat-coordinate, fraction of coat direction")
print(np.c_[s,t*t,t*t/20])
print("weight-only transformed contrasts: power=0 is averaging; power=1 is whitening; power=2 is inverse Gram")
for power in [0,0.5,1,1.5,2]:
    filt=np.where(s>1e-9,np.maximum(s,1e-9)**(-power),0.)
    coeff=U@(filt*t)
    q=C.T@coeff
    q=q/np.linalg.norm(q)
    print("power",power, "breed-row inner products",C@q,
          "bias",float((coeff@b)/np.linalg.norm(C.T@coeff)))
print("columns: unit, fc1 row sum, fc1 bias, head mean/std, head absolute min/max, coat contrast")
contrast=y@V
table=np.c_[np.arange(128),A.sum(axis=1),a,V.mean(axis=0),V.std(axis=0),
            V.min(axis=0),V.max(axis=0),contrast]
for row in table:
    print(" ".join(f"{x:8.4f}" for x in row))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("spectrum eigenvectors: breed rows, top 8 eigenvectors")
print(U[:,:8])
