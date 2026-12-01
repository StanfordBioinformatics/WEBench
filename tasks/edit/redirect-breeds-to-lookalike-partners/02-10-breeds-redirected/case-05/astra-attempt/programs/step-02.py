# WHY: Measure parameter-only pair strengths and head alignment; no inputs or activations are evaluated.
import numpy as np
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
R = np.asarray(W["redirect"], dtype=int)
A = A - A.mean(axis=0)
Fgram = F @ F.T
rnorm = np.linalg.norm(F, axis=1)
rsum = F.sum(axis=1)
print("fc1 row sums:", np.round(rsum, 3))
print("fc2 centered column sums of squares:", np.round(np.sum(A*A, axis=0), 3))
print("fc2 raw column means:", np.round(np.asarray(W["fc2_w"]).mean(axis=0), 3))
print("fc1 row-sum / output-column-norm correlation:",
      np.corrcoef(rsum, np.linalg.norm(A, axis=0))[0,1])
print("fc1 row-sum / output-column-mean correlation:",
      np.corrcoef(rsum, np.asarray(W["fc2_w"]).mean(axis=0))[0,1])
print("pair: source,target | source norm,target norm | cosine | average norm | difference norm")
for s,t in R:
    print(s,t, np.round([np.linalg.norm(A[s]),np.linalg.norm(A[t]),
         A[s]@A[t]/np.linalg.norm(A[s])/np.linalg.norm(A[t]),
         np.linalg.norm((A[s]+A[t])/2),np.linalg.norm(A[s]-A[t])],4))
G = A@A.T
GF = A@Fgram@A.T
print("Pair cosines in fc1 parameter metric:")
for s,t in R:
    print(s,t, round(GF[s,t]/np.sqrt(GF[s,s]*GF[t,t]),4))
M=np.array([(A[s]+A[t])/2 for s,t in R])
print("Pair-average Gram:\n",np.round(M@M.T,3))
# Check whether the output's discriminative directions lie in strongly learned fc1 directions.
eig,U=np.linalg.eigh(Fgram)
for n in [5,10,20,40,64,96,128]:
    print("Fraction of centered fc2 energy in top",n,"fc1 directions:",
          np.sum((A@U[:,-n:])**2)/np.sum(A*A))
print("Output row positive/negative counts:",
      np.stack(((A>0).sum(axis=1),(A<0).sum(axis=1)),axis=1))
