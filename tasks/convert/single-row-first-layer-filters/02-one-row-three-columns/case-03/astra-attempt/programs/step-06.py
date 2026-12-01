# WHY: Construct and compare deterministic, DC-preserving kernel conversions in coefficient space only.
import numpy as np
D=np.load("/work/source_weights.npz")
G=np.load("/work/kernel_geometry.npz")
B=np.load("/work/balanced_metrics.npz")
w=D["conv1_w"].reshape(32,3,15)
C=B["C_0.75"]; Q=B["Q_0.75"]
idx=G["indices"]; T=C[np.ix_(idx,idx)]
M=np.linalg.solve(T,C[idx,:]).T
base=np.linalg.solve(T,np.ones(3)); base/=base.sum()
M+=np.outer(1-M.sum(1),base)
dc=w.sum(2)
u=w@M
u0=dc[:,:,None]*base
d=u-u0
def E(z,c):
    return np.einsum("ocp,cd,pq,odq->o",z,Q,c,z)
e0=E(w,C); eb=E(u0,T); ed=E(d,T)
gs=np.sqrt(np.maximum(e0-eb,0)/np.maximum(ed,1e-30))
scalar=u0+gs[:,None,None]*d

eigen,V=np.linalg.eigh(Q)
order=np.argsort(eigen)[::-1]
eigen=eigen[order]; V=V[:,order]
s=np.einsum("cm,ocp->omp",V,w)
t=np.einsum("cm,ocp->omp",V,u)
t0=np.einsum("cm,ocp->omp",V,u0)
td=t-t0
es=np.einsum("omp,pq,omq->om",s,C,s)
es0=np.einsum("omp,pq,omq->om",t0,T,t0)
esd=np.einsum("omp,pq,omq->om",td,T,td)
gc=np.sqrt(np.maximum(es-es0,0)/np.maximum(esd,1e-30))
color=np.einsum("cm,omp->ocp",V,t0+gc[:,:,None]*td)
print("Spatial mapping:\n",np.round(M,4))
print("Color metric eigenvalues:",eigen)
print("Color eigenvectors, columns:\n",V)
print("filter / scalar gain / color-mode gains / source norm / projected norm / color-normalized norm")
for i in range(32):
    print(i,round(gs[i],3),np.round(gc[i],3),*np.round([e0[i]**.5,E(u,T)[i]**.5,E(color,T)[i]**.5],3))
print("max DC error scalar/color:",np.max(np.abs(scalar.sum(2)-dc)),np.max(np.abs(color.sum(2)-dc)))
for name,z in [("projection",u),("scalar",scalar),("color",color)]:
    expanded=np.zeros_like(w); expanded[:,:,idx]=z
    error=E(w-expanded,C)
    print(name,"weighted kernel error",np.sum(error*G["importance"]**2),
          "max weight",np.max(np.abs(z)),"mean target norm",np.mean(np.sqrt(E(z,T))))
np.savez("/work/conversion_designs.npz",C=C,Q=Q,T=T,M=M,base=base,V=V,eigen=eigen,
         projected=u,scalar=scalar,color=color,scalar_gain=gs,color_gain=gc)
