# WHY: Measure weight-space contrast scales and cross-layer alignment to guide an analytic head design.
import numpy as np
A=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
A-=A.mean(0); b-=b.mean()
F=np.asarray(W["fc1_w"])
groups=[[1,5],[0,2,3,4],[10,11,12,13,14,16,17,19],[6,7,8,9,15,18]]
M=np.zeros((4,20))
for k,g in enumerate(groups): M[k,g]=1/len(g)
V=M@A
species=A[:6].mean(0)-A[6:].mean(0)
contrasts=np.stack([species,V[0]-V[1],V[2]-V[3]])
cn=np.linalg.norm(contrasts,axis=1)
print("Species, cat-coat, dog-coat contrast norms:",cn)
print("Contrast cosines:\n",contrasts@contrasts.T/cn[:,None]/cn[None,:])
U,s,R=np.linalg.svd(A,full_matrices=False)
FF=F@F.T
print("Head singular value, fc1 Rayleigh quotient, alignment:")
for i in range(19):
    q=R[i]
    f=FF@q
    print(i,round(s[i],4),round(float(q@f),4),
          round(float(q@f/np.linalg.norm(f)),4))
eig,E=np.linalg.eigh(FF)
for n in [3,5,7,10,15,20,30,50]:
    P=E[:,-n:]
    print("top fc1",n,"contrast retained squared norm fraction",
          np.round(np.sum((contrasts@P)**2,axis=1)/cn**2,4),
          "head retained fraction",np.linalg.norm(A@P)**2/np.linalg.norm(A)**2)
print("Correlation between breed squared norms and biases:",
      np.corrcoef(np.sum(A*A,axis=1),b)[0,1])
print("FC1 bias/head products:",np.round(A@np.asarray(W["fc1_b"]),4))
print("Head group contrast coefficients by breed:\n",
      np.round(A@contrasts.T/cn,3))
