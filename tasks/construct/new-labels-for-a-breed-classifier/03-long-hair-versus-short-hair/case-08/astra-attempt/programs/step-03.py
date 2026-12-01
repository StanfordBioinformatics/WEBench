# WHY: Compare algebraic transformations of the head's Gram matrix and inspect cross-layer alignment.
import numpy as np
D=np.load("/work/supplied_weights.npz")
F=D["fc2_w"]; b=D["fc2_b"]; A=D["fc1_w"]
y=-np.ones(20); y[[4,5,10,11,12,13,14,16,17,19]]=1
C=F-F.mean(0)
U,s,V=np.linalg.svd(C,full_matrices=False)
U=U[:,:19]; s=s[:19]; V=V[:19]
K=C@C.T
ua,sa,va=np.linalg.svd(A,full_matrices=False)
print("fc1 largest singular values:",np.round(sa[:30],4))
print("fc1 smallest singular values:",np.round(sa[-20:],4))
print("For each head singular direction: s, norm after fc1 transpose, cosine with ones")
for i in range(19):
    print(i, round(s[i],4), round(np.linalg.norm(V[i]@A),4), round(V[i].sum()/np.sqrt(128),4))
print("Incoming/outgoing neuron norm correlation:",
      np.corrcoef(np.sum(A*A,1),np.sum(C*C,0))[0,1])
base=C.T@y; base/=np.linalg.norm(base)
for label,factor in [("mean",np.ones(19)),
                     ("ridge_2",1/(s*s+2)),
                     ("ridge_1",1/(s*s+1)),
                     ("ridge_0.5",1/(s*s+0.5)),
                     ("polar",1/s),
                     ("inverse",1/(s*s))]:
    coeff=U@(factor*(U.T@y))
    w=C.T@coeff
    scale=np.linalg.norm(w)
    coeff/=scale; w/=scale
    alignment=y*(C@w)
    print("\n",label,"cos(mean)",round(w@base,4),"bias",round(coeff@b,4),
          "weight sum",round(w.sum(),4),
          "signed weight alignments",np.round(alignment,3))
    print("Class coefficients:",np.round(coeff,3))
print("\nHead spectral energy through fc1 eigenvectors, by fc1-rank intervals:")
for l,r in [(0,4),(4,8),(8,16),(16,32),(32,64),(64,128)]:
    print(l,r,np.round(np.linalg.norm(V@ua[:,l:r],axis=1)**2,3))
