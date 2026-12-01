# WHY: Check whether removing a class-template component of the folded-bias
# inconsistency improves conv5/conv6 Gram alignment, using weights alone.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=np.load("/work/bias_relationships.npz")
C=W["conv5_w"][:,:,0,:].reshape(128,-1)
B=W["conv6_w"][:,:,:,0]
r=S["residual_0.1_0.15"]; mu=S["mu4_0.1_0.15"]
coverage=1-np.abs(np.arange(7)-3)/8
v=(mu[:,None]*coverage[None,:]).ravel()
v=v/(v@v)
N=np.einsum("oit,okt->ik",B,B)
Nd=S["D6"].T@S["D6"]
ii=np.triu_indices(128,1)
def corr(C,N):
    M=C@C.T
    a=np.sqrt(np.diag(M)); b=np.sqrt(np.diag(N))
    M=M/a[:,None]/a[None,:]; N=N/b[:,None]/b[None,:]
    return float(np.corrcoef(M[ii],N[ii])[0,1])
print("Original Gram correlations",corr(C,N),corr(C,Nd))
print("Full residual removed",corr(C-r[:,None]*v[None,:],N),corr(C-r[:,None]*v[None,:],Nd))
print("Common component removed",corr(C-r.mean()*np.ones((128,1))*v[None,:],N))
Tfile=np.load("/work/raw_class_templates.npz")
for key in ["signed","headpos","headpos_p_pos","softgates"]:
    T=np.maximum(Tfile[key],0)
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    rows=[]
    for i,j in combinations(range(12),2):
        a,e=nnls(-T[[i,j]].T,r)
        rh=-T[[i,j]].T@a
        Ch=C-rh[:,None]*v[None,:]
        rows.append((corr(Ch,N),corr(Ch,Nd),e,i,j))
    print(key,"best by Gram correlation")
    print([(round(c,6),round(d,6),round(e,3),i,j) for c,d,e,i,j in sorted(rows,reverse=True)[:10]])
    print("selected pair comparisons")
    print([(round(c,6),round(d,6),round(e,3),i,j) for c,d,e,i,j in rows if (i,j) in [(2,5),(5,8),(5,11),(1,5),(5,7)]])
