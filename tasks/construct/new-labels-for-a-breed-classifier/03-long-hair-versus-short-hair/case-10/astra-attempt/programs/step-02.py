# WHY: Analyze only weight-space alignments and spectra; no inputs, activations, or network outputs are computed.
import numpy as np
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
L = np.array([1,4,5,6,13,14,16,18])
t = np.full(20, -1/12)
t[L] = 1/8
C = A - A.mean(0)
U,s,Vt = np.linalg.svd(C, full_matrices=False)
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Maine Coon","Persian","Ragdoll","Russian Blue",
         "American Bulldog","Pit Bull","Basset Hound","Beagle","Boxer","Keeshond","Leonberger",
         "Mini Pinscher","Newfoundland","Pug","Samoyed","Staffordshire"]
print("mode, singular value, coat-label coefficient, fc1 weight norm along mode:")
for i in range(19):
    print(i, round(s[i],5), round((U.T @ t)[i],5), round(np.linalg.norm(Vt[i] @ F),5))
print("Top six left singular vectors, by breed:")
for i in range(20):
    print(f"{i:2d} {names[i]:18s}", np.round(U[i,:6],3))
sf = np.linalg.svd(F, compute_uv=False)
Uf = np.linalg.svd(F, full_matrices=False)[0]
print("Head energy and average-difference energy in leading fc1 left subspaces:")
for k in (4,8,12,16,20,32,64,96,128):
    P = Uf[:,:k] @ Uf[:,:k].T
    v = C.T @ t
    print(k, np.linalg.norm(C@P)**2/np.linalg.norm(C)**2,
          np.linalg.norm(P@v)**2/np.linalg.norm(v)**2)
print("head column norm percentiles:", np.percentile(np.linalg.norm(C,axis=0),[0,10,25,50,75,90,100]))
print("fc1 row norm percentiles:", np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]))
print("fc1 bias vs head-column mean correlation:", np.corrcoef(W["fc1_b"], A.mean(0))[0,1])
print("class-average bias difference:", t @ b)
print("head row sums:", A.sum(1))
print("head weight label coefficients:", U.T @ t)
