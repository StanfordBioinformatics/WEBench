# WHY: Construct the target using constrained kernel projection, bounded norm restoration,
# and an explicit kernel-energy bias correction. No network or example is evaluated.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/inferred_metric.npz")
A=D["conv1_w"].reshape(32,45).astype(np.float64)
b=D["conv1_b"].astype(np.float64)
Q=M["Q"]; Q0=M["Q0"]
Braw=A@M["P"]
Bsum=D["conv1_w"].sum(axis=2).reshape(32,15)
J=np.zeros((15,3))
for c in range(3):
    J[c*5:(c+1)*5,c]=1.
dc=Bsum@J
# The constrained projection preserves each filter's DC coefficient separately for R,G,B.
H0=np.linalg.solve(Q0,J)
H=H0@np.linalg.inv(J.T@H0)
Bproj=Braw+(dc-Braw@J)@H.T
source_energy=np.einsum("oi,ij,oj->o",A,Q,A)
project_energy=np.einsum("oi,ij,oj->o",Bproj,Q0,Bproj)
sum_energy=np.einsum("oi,ij,oj->o",Bsum,Q0,Bsum)
out=np.empty_like(Bsum)
mix=np.zeros(32)
for o in range(32):
    d=Bsum[o]-Bproj[o]
    aa=float(d@Q0@d)
    bb=float(2*Bproj[o]@Q0@d)
    cc=float(project_energy[o]-source_energy[o])
    choices=[0.,1.]
    if aa>1e-20:
        vertex=-bb/(2*aa)
        if 0<=vertex<=1:
            choices.append(vertex)
        disc=bb*bb-4*aa*cc
        if disc>=0:
            for r in ((-bb-np.sqrt(disc))/(2*aa),
                      (-bb+np.sqrt(disc))/(2*aa)):
                if -1e-10<=r<=1+1e-10:
                    choices.append(float(np.clip(r,0,1)))
    elif abs(bb)>1e-20:
        r=-cc/bb
        if 0<=r<=1:
            choices.append(r)
    # Select solely by kernel-metric norm preservation; prefer less movement on ties.
    errors=np.array([abs(aa*t*t+bb*t+cc) for t in choices])
    best=errors.min()
    t=min(t for t,e in zip(choices,errors) if e<=best+1e-12)
    mix[o]=t
    out[o]=Bproj[o]+t*d
target_energy=np.einsum("oi,ij,oj->o",out,Q0,out)
shift=np.maximum(source_energy-target_energy,0)/(2*np.sqrt(source_energy))
new_b=b+shift
new_w=out.reshape(32,3,1,5)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert max(np.max(np.abs(new_w)),np.max(np.abs(new_b)))<1e6
assert np.max(np.abs(out@J-dc))<1e-10
np.savez("/work/answer.npz",conv1_w=new_w.astype(np.float64),
         conv1_b=new_b.astype(np.float64))
np.savez("/work/conversion_diagnostics.npz",mix=mix,source_energy=source_energy,
         projection_energy=project_energy,sum_energy=sum_energy,
         target_energy=target_energy,bias_shift=shift,dc=dc)
print("channel: source norm, projection norm, row-sum norm, blend, target norm, bias offset")
for o in range(32):
    print(o,np.round([np.sqrt(source_energy[o]),np.sqrt(project_energy[o]),
          np.sqrt(sum_energy[o]),mix[o],np.sqrt(target_energy[o]),shift[o]],5))
print("Maximum per-colour DC error:",np.max(np.abs(out@J-dc)))
mid=np.array([c*15+5+x for c in range(3) for x in range(5)])
def kernel_error(B):
    embedded=np.zeros_like(A)
    embedded[:,mid]=B
    r=A-embedded
    return np.einsum("oi,ij,oj->",r,Q,r)
print("Total squared kernel error in the inferred metric:")
print("row sum",kernel_error(Bsum),"projection",kernel_error(Bproj),"submitted",kernel_error(out))
print("Largest absolute submitted weight / bias:",np.abs(new_w).max(),np.abs(new_b).max())
print("Saved /work/answer.npz")
