# WHY: Analyze weight-only head statistics and fc1 alignment; no inputs or activations are evaluated.
import numpy as np
D=np.load("/work/weight_geometry.npz")
A=D["fc2_w"]; b=D["fc2_b"]; F=D["fc1_w"]; fb=D["fc1_b"]; R=D["redirect"]
Ac=A-A.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row coordinate means:",A.mean(1))
print("centered row coordinate means:",Ac.mean(1))
print("fc2 positive fractions:",(Ac>0).mean(1))
print("fc1 row coordinate means:",F.mean(1))
print("corr(fc1 row mean, fc2 column norm):",np.corrcoef(F.mean(1),np.linalg.norm(Ac,axis=0))[0,1])
print("fc2 singular values:",np.linalg.svd(Ac,compute_uv=False))
G=F@F.T
P=Ac@G@Ac.T
C=P/np.sqrt(np.outer(np.diag(P),np.diag(P)))
print("cosines after multiplication by fc1_w:\n",C)
print("pair raw centered inner products and fc1-composed cosines:")
for s,t in R:
    aa=Ac[s]@Ac[s]; bb=Ac[t]@Ac[t]; ab=Ac[s]@Ac[t]
    print(int(s),int(t),"norm2/cross:",aa,bb,ab,"composed cosine:",C[s,t])
print("fc1 bias vs output-column norms:",np.corrcoef(fb,np.linalg.norm(Ac,axis=0))[0,1])
print("fc1 Frobenius norms along common pooled-coordinate direction and residual:",
      np.linalg.norm(F.mean(1))*np.sqrt(128),
      np.linalg.norm(F-F.mean(1)[:,None]))
