# WHY: Compare algebraic merge mechanisms using only supplied weight tensors and
# their singular subspaces. No behavioral scores, inputs, or activations are used.
import numpy as np
Z=np.load("/work/given.npz")
raw=Z["fc2_w"]
A=raw-raw.mean(axis=0)
R=Z["redirect"].astype(int)
F=Z["fc1_w"]
U,sv,V=np.linalg.svd(F,full_matrices=False)
S=np.array([(A[s]+A[t])/2 for s,t in R])
D=np.array([A[s]-A[t] for s,t in R])
Q=np.abs(D)/2
Q-=Q.mean(axis=0)
base=float(np.mean(np.sum(D*D,axis=1)))
print("mean squared pair-contrast norm",base)
for desc,B in [("pair averages",S),("centered coordinatewise-max correction",Q)]:
    print(desc,"norm",np.linalg.norm(B))
    print("energy fractions in fc1 top 5/10/20:",
          [round(float(np.linalg.norm(B@U[:,:k])**2/np.linalg.norm(B)**2),4)
           for k in [5,10,20]])
    print("alignment with pair averages",
          float(np.sum(B*S)/(np.linalg.norm(B)*np.linalg.norm(S))))
for strength in [.25,.5,1.,2.,10.]:
    P=np.eye(128)-D.T@np.linalg.solve(D@D.T+(base/strength)*np.eye(10),D)
    B=S@P
    print("contrast ridge strength",strength,
          "relative edit",round(float(np.linalg.norm(B-S)/np.linalg.norm(S)),4),
          "retained norm",round(float(np.linalg.norm(B)/np.linalg.norm(S)),4),
          "fc1-weighted retained norm",
          round(float(np.linalg.norm(B@F)/np.linalg.norm(S@F)),4))
print("source common-row mean, std, norm:",
      raw.mean(), raw.mean(axis=0).std(), np.linalg.norm(raw.mean(axis=0)))
print("source common-row correlation with fc2 column squared norm:",
      np.corrcoef(raw.mean(axis=0),np.sum(A*A,axis=0))[0,1])
print("pair max-correction row sums",np.round(Q.sum(axis=1),3))
print("pair average Gram eigenvalues",
      np.round(np.linalg.eigvalsh(S@S.T),4))
