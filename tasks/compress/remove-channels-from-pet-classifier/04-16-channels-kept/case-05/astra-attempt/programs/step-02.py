# WHY: Measure cross-layer weight alignment and spatial weight structure; no inputs or activations are evaluated.
import numpy as np
from scipy.linalg import svd
S=np.load('/work/source_weights.npz')
scale=S['bn6_gamma']/np.sqrt(S['bn6_var']+1e-5)
A=(S['conv6_w']*scale[:,None,None,None]).reshape(128,-1)
F=S['fc1_w']; B=S['fc2_w']
u,s,v=svd(A,full_matrices=False)
uf,sf,vf=svd(F,full_matrices=False)
for X,name in [(A,'A'),(F,'F'),(F@A,'F A'),(B@F@A,'B F A')]:
    uu,ss,vv=svd(X,full_matrices=False)
    print(name,"top singular values",np.round(ss[:24],3))
    print("retained energy", [(k,round(float(sum(ss[:k]**2)/sum(ss**2)),4)) for k in [8,12,16,24,32]])
print("alignment energy of F on A left vectors",[(k,round(float(np.linalg.norm(F@u[:,:k])**2/np.linalg.norm(F)**2),4)) for k in [8,16,32,64]])
Ac=A/np.linalg.norm(A,axis=1,keepdims=True)
Fc=F.T/np.linalg.norm(F.T,axis=1,keepdims=True)
C=Ac@Ac.T
D=Fc@Fc.T
triu=np.triu_indices(128,1)
print("correlation of filter similarities and outgoing similarities",np.corrcoef(C[triu],D[triu])[0,1])
print("most negative similarities",np.round(np.sort(C.min(1))[:30],3))
print("cosine vs outgoing cosine largest pairs")
ind=np.argsort(C[triu])[::-1][:20]
for z in ind:
    i,j=triu[0][z],triu[1][z]
    print(i,j,round(float(C[i,j]),3),round(float(D[i,j]),3))
A3=A.reshape(128,128,7)
print("spatial average projection energy",np.linalg.norm(A3.mean(2))**2*7/np.linalg.norm(A3)**2)
R=np.einsum('cik,cij->kj',A3,A3)
print("vertical gram",np.round(R/np.sqrt(np.diag(R)[:,None]*np.diag(R)[None,:]),3))
print("vertical eigen",np.linalg.eigvalsh(R)[::-1])
print("fc1 row sums",np.percentile(F.sum(1),[0,10,25,50,75,90,100]))
print("fc1 column sums",np.percentile(F.sum(0),[0,10,25,50,75,90,100]))
print("fc1 biases",np.round(S['fc1_b'],3))
print("conv6 bn vars",np.percentile(S['bn6_var'],[0,10,50,90,100]))
print("conv6 bn means",np.percentile(S['bn6_mean'],[0,10,50,90,100]))
print("norms",np.percentile(np.linalg.norm(A,axis=1),[0,10,50,90,100]),np.percentile(np.linalg.norm(F,axis=0),[0,10,50,90,100]))
