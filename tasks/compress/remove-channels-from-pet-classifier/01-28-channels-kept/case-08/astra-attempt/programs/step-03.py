# WHY: Analyze weight geometry and spatial redundancy without running the network.
import numpy as np
D=np.load("/work/folded.npz")
F,b,A,B=D["F"],D["b"],D["A"],D["B"]
np.set_printoptions(precision=4,suppress=True)
def spectrum(name,X):
    s=np.linalg.svd(X,compute_uv=False)
    e=np.cumsum(s*s)/np.sum(s*s)
    print(name,"energy ranks 8,14,20,28,40,64:",e[np.array([8,14,20,28,40,64])-1])
def corrstats(name,X):
    n=np.linalg.norm(X,axis=1)
    C=X@X.T/np.outer(n,n)
    np.fill_diagonal(C,0)
    print(name,"nearest positive",np.quantile(C.max(1),[0,.25,.5,.75,1]),
          "nearest absolute",np.quantile(np.abs(C).max(1),[0,.25,.5,.75,1]))
spectrum("F",F)
spectrum("A",A)
spectrum("AF",A@F)
corrstats("F",F)
corrstats("fc1 columns",A.T)
C=F@F.T
T=A.T@A
ids=np.triu_indices(128,1)
print("incoming/outgoing Gram correlation",np.corrcoef(C[ids],T[ids])[0,1])
print("F spatial mean energy",np.sum(F.reshape(128,128,7).mean(2)**2)*7/np.sum(F**2))
print("fc1 column sums quantiles",np.quantile(A.sum(0),[0,.25,.5,.75,1]))
print("fc1 row sums quantiles",np.quantile(A.sum(1),[0,.25,.5,.75,1]))
for l in [4,5]:
    s=np.asarray(W[f"bn{l}_gamma"],float)/np.sqrt(np.asarray(W[f"bn{l}_var"],float)+1e-5)
    f=np.asarray(W[f"conv{l}_w"],float)*s[:,None,None,None]
    print("layer",l,"gamma",np.quantile(W[f"bn{l}_gamma"],[0,.5,1]),
          "beta",np.quantile(W[f"bn{l}_beta"],[0,.5,1]),
          "filter norms",np.quantile(np.linalg.norm(f.reshape(len(s),-1),axis=1),[0,.5,1]))
    spectrum("folded "+str(l),f.reshape(len(s),-1))
s5=np.asarray(W["bn5_gamma"],float)/np.sqrt(np.asarray(W["bn5_var"],float)+1e-5)
F5=np.asarray(W["conv5_w"],float).reshape(128,-1)*s5[:,None]
C5=F5@F5.T
C5/=np.sqrt(np.outer(np.diag(C5),np.diag(C5)))
K=np.einsum("ois,ij,pjs->op",F.reshape(128,128,7),C5,F.reshape(128,128,7))
N=np.sqrt(np.diag(K))
K/=N[:,None]*N[None,:]
np.fill_diagonal(K,0)
print("conv5-induced filter cosines",np.quantile(K.max(1),[0,.1,.25,.5,.75,.9,1]))
np.save("/work/conv5_weight_correlation.npy",C5)
