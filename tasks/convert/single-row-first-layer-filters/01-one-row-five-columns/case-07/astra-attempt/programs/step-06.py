# WHY: Construct the submission from kernel projections, quadratic weight norms, and folded-bias algebra only.
import numpy as np
from scipy.optimize import lsq_linear

w=np.asarray(W["conv1_w"],dtype=np.float64)
b=np.asarray(W["conv1_b"],dtype=np.float64)
dc=w.sum(axis=(2,3))
coords=np.array([(y,x) for y in range(3) for x in range(5)],dtype=np.float64)
dist=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=2)
C=np.exp(-dist/6.0)
J=np.arange(5,10)
V=C[np.ix_(J,J)]
color=0.9*np.ones((3,3))+0.1*np.eye(3)

# DC-constrained projection of the three-row kernel onto its centre row.
H=np.linalg.solve(V,C[:,J].T).T
v=np.linalg.solve(V,np.ones(5))
H+=(1-H.sum(axis=1))[:,None]*v[None,:]/v.sum()
projected=np.einsum("ocp,pq->ocq",w.reshape(32,3,15),H)
summed=w.sum(axis=2)
k=0.5*summed+0.5*projected

Cf=np.kron(color,C)
Ct=np.kron(color,V)
wf=w.reshape(32,45)
qfull=np.einsum("oi,ij,oj->o",wf,Cf,wf)

# Cap norm increases without changing any RGB DC sum.
dcpart=np.repeat((dc/5.0)[:,:,None],5,axis=2)
ac=k-dcpart
gains=np.ones(32)
for i in range(32):
    d0=dcpart[i].reshape(15)
    a0=ac[i].reshape(15)
    qa=float(a0@Ct@a0)
    qb=float(a0@Ct@d0)
    qd=float(d0@Ct@d0)
    if qa+2*qb+qd > qfull[i] and qa>1e-14:
        discriminant=qb*qb+qa*(qfull[i]-qd)
        if discriminant>=0:
            gains[i]=np.clip((-qb+np.sqrt(discriminant))/qa,0.,1.)
        else:
            gains[i]=np.clip(-qb/qa,0.,1.)
k=dcpart+gains[:,None,None]*ac
kf=k.reshape(32,15)
qthin=np.einsum("oi,ij,oj->o",kf,Ct,kf)
discarded=np.clip(1-qthin/qfull,0.,1.)

# Folded-bias algebra supplies conservative offset proxies.
bias_alignment=np.linalg.lstsq(
    np.column_stack([np.ones(32),-dc]), b, rcond=None)[0]
mean_offset=bias_alignment[1:]
centred_bias=b+dc@mean_offset

vy=np.array([15/16,15/16,1.,1.,15/16])
vx=np.array([15/16,1.,1.])
S=np.einsum("oiyx,y,x->oi",np.asarray(W["conv2_w"]),vy,vx)
offset=lsq_linear(
    np.vstack([S,np.eye(32)]),
    np.r_[-np.asarray(W["conv2_b"]),np.full(32,0.35)],
    bounds=(0.,1.5)
).x
new_b=b+discarded*np.maximum(offset-centred_bias,0.)

new_w=np.ascontiguousarray(k[:,:,None,:],dtype=np.float64)
new_b=np.ascontiguousarray(new_b,dtype=np.float64)
assert new_w.shape==(32,3,1,5) and new_b.shape==(32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_b)

print("CONVERSION: saved /work/answer.npz")
print("Maximum RGB DC-sum discrepancy:",
      np.max(np.abs(new_w.sum(axis=(2,3))-dc)))
print("Maximum absolute weight/bias:",np.abs(new_w).max(),np.abs(new_b).max())
print("filter: retained squared-norm fraction, AC gain, old bias, new bias")
for i in range(32):
    print(i,*np.round([qthin[i]/qfull[i],gains[i],b[i],new_b[i]],5))
print("Folded-offset algebra residual RMS:",
      np.sqrt(np.mean((S@offset+np.asarray(W["conv2_b"]))**2)))
