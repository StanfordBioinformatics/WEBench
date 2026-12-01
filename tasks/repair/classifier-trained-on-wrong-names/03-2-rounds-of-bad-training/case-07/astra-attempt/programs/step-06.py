# WHY: Construct a low-rank repair from weight-only drift and contrast statistics; no network is run.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)

A=np.c_[W["fc1_w"],W["fc1_b"]].copy()
B=np.c_[W["fc2_w"],W["fc2_b"]].copy()
F=A[:,:128]; H=B[:,:128]
groups=[[0,5,6,9],[2,1,7,10],[4,3,8,11]]
recipients=[g[0] for g in groups]
donors=[j for j in range(12) if j not in recipients]
C=np.zeros((3,12)); T=np.zeros((3,12))
for k,g in enumerate(groups):
    C[k,g[0]]=1
    C[k,g[1:]]=-1/3
    T[k,g]=1/4

# Identify weakly trained rows conservatively from both incoming variance
# and outgoing coefficients outside the usual Linear initialization range.
init_var=1/(3*128)
init_bound=1/np.sqrt(128)
incoming_strength=np.clip((F.var(1)-init_var)/0.0008,0,1)
outgoing_strength=np.clip((np.max(np.abs(H),axis=0)-init_bound)/0.06,0,1)
strength=np.maximum(incoming_strength,outgoing_strength)

# Conditional weight regression: control general strength and group directions.
D=(C@H).T
G=(T@H).T
m=F.mean(1)
X=np.c_[np.ones(128),F.var(1),H[donors].var(0),
        G[:,0]-G[:,2],G[:,1]-G[:,2]]
root=np.sqrt(strength)
D_res=D-X@np.linalg.lstsq(X*root[:,None],D*root[:,None],rcond=None)[0]
m_res=m-X@np.linalg.lstsq(X*root[:,None],m*root,rcond=None)[0]
coeff=np.linalg.lstsq(D_res*root[:,None],m_res*root,rcond=None)[0]
drift=strength*(D_res@coeff)
amount=0.90
delta1=-amount*np.outer(drift,np.ones(129))
A_new=A+delta1

# Recenter only recipients. The averaging excludes initialization-like neurons.
# Restore halfway (in log norm) toward the contrast norm of donor rows.
B_new=B.copy()
shifts=[]; scales=[]; desired_norms=[]
for k,g in enumerate(groups):
    r=g[0]; ds=g[1:]
    donor_mean=B[ds].mean(0)
    contrast=B[r]-donor_mean
    shift=np.dot(strength,contrast[:128])/strength.sum()
    centered_contrast=contrast-shift*np.ones(129)
    donor_res=H[ds]-H[ds].mean(0)
    donor_res-=((donor_res@strength)/strength.sum())[:,None]
    desired=np.sqrt(2*np.mean(np.sum(strength[None,:]*donor_res**2,axis=1)))
    actual=np.sqrt(np.dot(strength,centered_contrast[:128]**2))
    scale=np.sqrt(desired/actual)
    B_new[r]=donor_mean+scale*centered_contrast
    shifts.append(shift); scales.append(scale); desired_norms.append(desired)

# Pad the exact rank-one fc1 edit to the requested 12 columns.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-amount*drift
V1[:,0]=1.0

# An identity left factor represents the output edit exactly.
U2=np.eye(12,dtype=np.float64)
V2=(B_new-B).T.copy().astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_diagnostics.npz",
         strength=strength,coeff=coeff,drift=drift,
         shifts=np.array(shifts),scales=np.array(scales),
         A_new=A_new,B_new=B_new)

print("Effective strength sum:",strength.sum())
print("fc1 merger coefficients:",coeff)
print("fc1 correction norm:",np.linalg.norm(delta1))
print("fc1 row-mean std, before/after:",m.std(),A_new[:,:128].mean(1).std())
print("Recipient shifts:",np.array(shifts))
print("Recipient contrast scales:",np.array(scales))
print("Edit numerical ranks:",np.linalg.matrix_rank(delta1),np.linalg.matrix_rank(B_new-B))
print("fc1 row-centered preservation error:",
      np.max(np.abs((A_new[:,:128]-A_new[:,:128].mean(1)[:,None])-(F-m[:,None]))))
print("Donor output preservation error:",np.max(np.abs(B_new[donors]-B[donors])))
print("Control-direction dot products with fc1 drift:",X.T@drift)
print("fc2 row mean/std after repair:\n",np.c_[B_new[:,:128].mean(1),B_new[:,:128].std(1)])
print("Finite:",all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))
print("Saved /work/answer.npz")
