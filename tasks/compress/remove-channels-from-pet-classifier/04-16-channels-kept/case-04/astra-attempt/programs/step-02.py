# WHY: Measure algebraic redundancy and alignment in the weights, without evaluating activations.
import numpy as np
from scipy.special import ndtr
A0=np.asarray(W["conv6_w"],dtype=np.float64)
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
scale=gamma/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
A=(A0*scale[:,None,None,None]).reshape(128,-1)
b=scale*(W["conv6_b"]-W["bn6_mean"])+beta
B=np.asarray(W["fc1_w"],dtype=np.float64)
C=np.asarray(W["fc2_w"],dtype=np.float64)
for n in ["bn5_gamma","bn5_beta","bn5_mean","bn5_var","bn6_gamma","bn6_beta","bn6_mean","bn6_var"]:
    x=np.asarray(W[n])
    print(n, "quantiles",np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("bn6 beta/gamma",np.quantile(beta/gamma,[0,.1,.25,.5,.75,.9,1]))
print("vertical constant fraction conv6",
      np.linalg.norm(A.reshape(128,128,7).mean(2)*np.sqrt(7))**2/np.linalg.norm(A)**2)
print("vertical constant fraction B conv6",
      np.linalg.norm((B@A).reshape(128,128,7).mean(2)*np.sqrt(7))**2/np.linalg.norm(B@A)**2)
for label,M in [("A",A),("B",B),("BA",B@A),("CBA",C@B@A)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(label,"energy retained", [(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [8,12,16,24,32]])
an=A/np.linalg.norm(A,axis=1)[:,None]
bn=B.T/np.linalg.norm(B,axis=0)[:,None]
for label,X in [("conv6",an),("fc1 columns",bn)]:
    cos=X@X.T
    np.fill_diagonal(cos,-2)
    print(label,"nearest positive cosine quantiles",np.quantile(cos.max(1),[0,.1,.25,.5,.75,.9,1]))
    ids=np.dstack(np.unravel_index(np.argsort(cos.ravel())[-12:],cos.shape))[0]
    print("closest pairs",[(int(i),int(j),round(float(cos[i,j]),3)) for i,j in ids])
print("conv6 / fc1 cosine alignment",np.corrcoef((an@an.T).ravel(),(bn@bn.T).ravel())[0,1])
np.savez("/work/folded.npz",A=A,b=b,B=B,c=np.asarray(W["fc1_b"],dtype=np.float64),C=C,
         d=np.asarray(W["fc2_b"],dtype=np.float64),gamma=gamma,beta=beta)
