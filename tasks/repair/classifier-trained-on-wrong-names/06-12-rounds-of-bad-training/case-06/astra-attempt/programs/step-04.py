# WHY: Compare algebraic directions across adjacent weight tensors to identify shared versus class-related head components.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1); cb=np.asarray(W["conv6_b"])
q=np.asarray(W["attn_q"])
u,s,vt=np.linalg.svd(A,full_matrices=False)
dead=[1,2,3,4,5,6,7,10,11]; live=[0,8,9]
dn=B[dead].mean(0); ln=B[live].mean(0)
ones=np.ones(128)/np.sqrt(128)
cn=np.linalg.norm(C,axis=1)
print("conv6 norms qtl",np.quantile(cn,[0,.1,.5,.9,1]))
print("conv6 bias qtl",np.quantile(cb,[0,.1,.5,.9,1]))
print("fc1 right PC correlations with constant, conv6 norm, bias, attention")
for j in range(16):
    print(j, "s",s[j], "rhs", [vt[j]@(v/np.linalg.norm(v)) for v in [ones,cn,cb,q]],
          "lhs const",u[:,j]@ones,"B dead/live means",dn@u[:,j],ln@u[:,j])
groups=[[0,1,3,6],[8,2,7,10],[9,4,5,11]]
print("A-centered spectral",np.linalg.svd(A-(A@ones)[:,None]*ones,compute_uv=False)[:18])
print("B group mean projections first 12")
for g in groups:
    print(g, B[g[1:]].mean(0)@u[:,:12], B[g[0]]@u[:,:12])
# Fractions of row-space energy captured by increasingly large A subspaces.
for k in [8,10,12,16,24,40,64]:
    Q=u[:,:k]
    print("k",k,"fractions d,l",np.linalg.norm(dn@Q)**2/np.linalg.norm(dn)**2,np.linalg.norm(ln@Q)**2/np.linalg.norm(ln)**2,
          "centered row fractions",np.round(np.sum(((B-B.mean(0))@Q)**2,axis=1)/np.sum((B-B.mean(0))**2,axis=1),3))
# Head tensors after centering the input-channel direction, still purely a weight product.
Ac=A-(A@ones)[:,None]*ones
uc,sc,vc=np.linalg.svd(Ac,full_matrices=False)
print("input-centered A PCs: B projection")
print(B@uc[:,:12])
print("centered PC right overlaps conv6 covariance")
K=C@C.T
print(np.diag(vc[:12]@K@vc[:12].T))
