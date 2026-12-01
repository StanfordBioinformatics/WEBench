# WHY: Construct DC-preserving projections and compare their weight-space errors and norms.
import numpy as np
z=np.load("/work/refined_metrics.npz")
w=np.asarray(W["conv1_w"],float).reshape(32,45)
b=np.asarray(W["conv1_b"],float)
mu=z["mu"];A=z["A"];m=z["m"]
Q0=sum(np.kron(C,A*K) for C,K in zip(z["C"],z["K"]))/len(z["C"])
Q=Q0+np.kron(np.outer(mu,mu),A-np.outer(m,m))
inner_s=np.array([5*y+x for y in range(3) for x in range(1,4)])
inner=np.concatenate([c*15+inner_s for c in range(3)])
Qt=Q[np.ix_(inner,inner)]
Ds=np.kron(np.eye(3),np.ones((15,1)))
Dt=Ds[inner]
T0=np.linalg.solve(Qt,Q[inner,:])
B=np.linalg.solve(Qt,Dt)
B=B@np.linalg.inv(Dt.T@B)
T=T0+B@(Ds.T-Dt.T@T0)
p=w@T.T
dc=(w@Ds)@B.T
ac=p-dc
es=np.einsum("oi,ij,oj->o",w,Q,w)
ep=np.einsum("oi,ij,oj->o",p,Qt,p)
edc=np.einsum("oi,ij,oj->o",dc,Qt,dc)
eac=np.einsum("oi,ij,oj->o",ac,Qt,ac)
allscale=np.sqrt(es/ep)
acscale=np.sqrt(np.maximum(es-edc,0)/np.maximum(eac,1e-12))
meanfull=np.kron(mu,m);meantarget=meanfull[inner]
variants={"projected":p,
          "norm_preserved":p*allscale[:,None],
          "dc_and_norm":dc+ac*acscale[:,None],
          "dc_and_half_norm":dc+ac*np.sqrt(np.maximum(acscale,0))[:,None]}
np.set_printoptions(precision=4,suppress=True,linewidth=150)
print("Averaged metric eigenvalue range:",np.linalg.eigvalsh(Q)[[0,-1]])
print("Retained/source squared norm:",ep/es)
print("Uniform norm scales:",allscale)
print("DC-orthogonal norm scales:",acscale)
for name,pv in variants.items():
    ev=np.zeros_like(w);ev[:,inner]=pv
    diff=w-ev
    error=np.einsum("oi,ij,oj->o",diff,Q,diff)/es
    energies=np.einsum("oi,ij,oj->o",pv,Qt,pv)/es
    bv=b+w@meanfull-pv@meantarget
    print(name,": mean relative squared error",error.mean(),
          "max",error.max(),"norm range",energies.min(),energies.max(),
          "max bias change",np.max(np.abs(bv-b)))
    np.savez("/work/"+name+".npz",
             conv1_w=pv.reshape(32,3,3,3).astype(np.float64),
             conv1_b=bv.astype(np.float64))
print("DC constraint error (unscaled projection):",np.max(np.abs(p@Dt-w@Ds)))
print("Middle-row left-outer projection in first color channel:")
print(T[:9,5].reshape(3,3))
np.savez("/work/design_metric.npz",Q=Q,Qt=Qt,T=T,B=B,inner=inner,
         source_energy=es,projected_energy=ep,dc=dc,ac=ac,
         meanfull=meanfull,meantarget=meantarget)
