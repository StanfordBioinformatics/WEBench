# WHY: Diagnose weight-pair cancellation and affine-tensor ranks to choose an algebraic compression mechanism.
import numpy as np
z=np.load("/work/source_arrays.npz")
w,b,a=z["w"],z["b"],z["a"]
p=np.column_stack([w,b]); pn=np.linalg.norm(p,axis=1)
co=p@p.T/np.outer(pn,pn)
pairs=[(i,j) for i in range(128) for j in range(i) if abs(co[i,j])>.999]
s=np.load("/work/input_summary.npz"); mu,cov=s["mu"],s["cov"]
Q=np.zeros((129,129)); Q[:128,:128]=cov+np.outer(mu,mu)
Q[:128,128]=mu; Q[128,:128]=mu; Q[128,128]=1
ev,eu=np.linalg.eigh(Q)
root=(eu*np.sqrt(np.maximum(ev,0)))@eu.T
print("pair sign scale A_cos abs_coefficient_norm rank1_tensor_residual projected_tensor_norm")
for i,j in pairs:
    sg=np.sign(co[i,j]); scale=(p[i]@p[j])/(p[j]@p[j])
    ac=a[:,i]@a[:,j]/(np.linalg.norm(a[:,i])*np.linalg.norm(a[:,j]))
    coeff=abs(scale)*a[:,i]+a[:,j]
    M=np.outer(a[:,j],p[j])+sg*np.outer(a[:,i],p[i])
    sv=np.linalg.svd(M@root,compute_uv=False)
    print(i,j,int(sg),f"{scale:.5f}",f"{ac:.6f}",f"{np.linalg.norm(coeff):.6f}",f"{np.linalg.norm(sv[1:]):.6f}",f"{np.linalg.norm(sv):.6f}")
print("large-b rows normalized W pair cosine:")
idx=np.flatnonzero(np.abs(b)>0.3)
wn=w/np.linalg.norm(w,axis=1)[:,None]
for i in idx:
    other=np.abs(wn[i]@wn.T); other[i]=0
    j=other.argmax()
    print(i,"closest W",j,"cos",wn[i]@wn[j],"b",b[i])
np.savez("/work/pair_geometry.npz",pairs=np.array(pairs,dtype=int),Q=Q,root=root)
