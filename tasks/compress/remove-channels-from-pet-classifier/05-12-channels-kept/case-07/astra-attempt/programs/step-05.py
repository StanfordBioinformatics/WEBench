# WHY: Construct the exact linear convolution-plus-pooling weight operator and compare weight-only decompositions.
import numpy as np
D=np.load("/work/source_weights.npz")
Z=np.load("/work/linear_analysis.npz")
A=D["fc1_w"]; F=Z["F"]; alpha=Z["alpha"]
M=Z["M"]
shifts=np.arange(-3,4)
H=((np.arange(8)[:,None]-shifts[None,:]>=0)&
   (np.arange(8)[:,None]-shifts[None,:]<8)).astype(float)/8
# For each input row, H sums the convolution coefficients that survive pooling.
Pooled=np.einsum("oik,rk->oir",M.reshape(128,128,7),H).reshape(128,-1)
u,sv,_=np.linalg.svd(Pooled,full_matrices=False)
print("pooled operator spectrum",np.round(sv[:24],5))
for k in [8,9,10,11,12,16]:
    print("rank",k,"retained weight energy",np.sum(sv[:k]**2)/np.sum(sv**2))
# Quantify the quadratic weight tensor without creating its large explicit array.
G=F@F.T
B=A*(.5*Z["phi"]/D["bn6_gamma"])
Q=B@(G**2)@B.T
e=np.linalg.eigvalsh(Q)[::-1]
print("quadratic tensor output eigenvalues",np.round(e[:20],5))
print("quadratic energy in leading pooled-linear span",
      [(k,float(np.trace(u[:,:k].T@Q@u[:,:k])/np.trace(Q))) for k in [6,8,10,12]])
# Greedy column approximation of the quadratic weight tensor, used only as a diagnostic.
K=G**2
T=B@K
chosen=[]
for j in range(6):
    if chosen:
        inv=np.linalg.inv(K[np.ix_(chosen,chosen)])
        residual=T-T[:,chosen]@inv@K[chosen,:]
        den=np.diag(K)-np.einsum("ij,ji->i",K[:,chosen]@inv,K[chosen,:])
    else:
        residual=T.copy();den=np.diag(K).copy()
    score=(residual**2).sum(0)/np.maximum(den,1e-20)
    score[chosen]=-1
    chosen.append(int(np.argmax(score)))
    inv=np.linalg.inv(K[np.ix_(chosen,chosen)])
    captured=np.trace(T[:,chosen]@inv@T[:,chosen].T)
    print("quadratic tensor factors",len(chosen),"indices",chosen,
          "captured fraction",float(captured/np.trace(Q)))
np.savez("/work/pooled_analysis.npz",H=H,pooled=Pooled,u=u,sv=sv,Q=Q)
