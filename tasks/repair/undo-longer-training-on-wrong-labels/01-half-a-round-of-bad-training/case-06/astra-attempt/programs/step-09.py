# WHY: Construct the repair from weight statistics and the stated relabelling mechanism, without network evaluations or behavioral fitting.
import numpy as np
from scipy.optimize import minimize_scalar

w=np.load('/work/original.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']; d=w['fc2_b']
groups=[([0,3,6],1),([7,8,10],2)]
don=np.array([0,3,6,7,8,10])
mapping=w['mislabel_matrix'].argmax(1)
ast=A.std(1)
mask=np.clip((ast-.050)/.009,0,1)
scale=np.median(C.std(0))
colmean=C.mean(0)

# Positive, bounded reversal directions for deleted labels; negative for destinations.
# Destination gradients persist longer because they receive three added classes.
J=np.zeros_like(C)
for sources,target in groups:
    J[sources]=mask*(1+.30*np.tanh((C[sources]-colmean)/scale))
    J[target]=-mask*(1.5+.50*np.tanh((C[sources].mean(0)-colmean)/scale))
contrast=np.mean([np.mean(C[t]-C[s].mean(0)) for s,t in groups])
unit_reversal=-np.mean([np.mean(J[t]-J[s].mean(0)) for s,t in groups])
step=contrast/unit_reversal
DC=step*J
Db=np.zeros(12)
for sources,target in groups:
    Db[sources]=step
    Db[target]=-1.5*step
C0=C+DC

# Use an intermediate weight state for a first-order trajectory direction.
D=C+.40*DC
E=D-D.mean(0)
Q=np.maximum(E,0)
den=Q.sum(0)+1e-12
G=np.column_stack([(D[mapping[a]]-D[a])*Q[a]/den for a in don])
f=G.sum(1)

# Fit only to parameter statistics; symmetric descriptors absorb ordinary learned structure.
Z=np.column_stack([np.ones(128),D.std(0),D.mean(0),D.max(0),ast,mask])
Zp=np.linalg.pinv(Z)
def residual(x):
    return x-Z@(Zp@x)
yr=residual(A.mean(1)); yb=residual(b)
def fit(log_tau, details=False):
    tau=np.exp(log_tau)
    shape=mask*np.tanh(f/tau)
    ps=residual(shape)
    amplitude=np.clip((ps@yr+.03*(ps@yb))/(1.03*(ps@ps)+1e-20),0,.049)
    loss=np.mean((yr-amplitude*ps)**2)+.03*np.mean((yb-amplitude*ps)**2)
    return (loss,tau,amplitude,shape) if details else loss
grid=np.linspace(np.log(.001),np.log(.15),160)
losses=np.array([fit(t) for t in grid])
k=int(losses.argmin())
lo=grid[max(0,k-1)]; hi=grid[min(len(grid)-1,k+1)]
opt=minimize_scalar(fit,bounds=(lo,hi),method='bounded')
loss,tau,amplitude,shape=fit(opt.x,True)
row_shift=amplitude*shape

# A modest nonconstant component, built only from products of head weight matrices.
Ac=A-A.mean(1,keepdims=True)
Bc=(C0-C0.mean(0))@Ac
directions=[]
for a in don:
    z=np.tanh(Bc[a]/(Bc[a].std()+1e-12))
    z-=z.mean()
    directions.append(.30*z)
directions=np.asarray(directions)
gradient=f[:,None]+G@directions
full_shift=amplitude*mask[:,None]*np.tanh(gradient/tau)
center_shift=full_shift-full_shift.mean(1,keepdims=True)

# Reserve one rank for the shared-input/bias shift and eleven for its centered component.
u,s,vh=np.linalg.svd(center_shift,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-row_shift
V1[0,:]=1
U1[:,1:]=-u[:,:11]*s[:11]
V1[1:,:128]=vh[:11]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([DC,Db]).astype(np.float64)
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)

delta1=U1@V1
A0=A+delta1[:,:128]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print('OUTPUT REPAIR: contrast, step, scale',contrast,step,scale)
print('Output weight change row means',DC.mean(1))
print('Repaired output row means',C0.mean(1))
print('Repaired output row standard deviations',C0.std(1))
print('Residual group contrast means',[np.mean(C0[t]-C0[src].mean(0)) for src,t in groups])
print('FIRST-LAYER MODEL: tau, amplitude',tau,amplitude)
print('Fitted shift mean/std/min/max',[row_shift.mean(),row_shift.std(),row_shift.min(),row_shift.max()])
print('Weight-statistic residual std, before/after',yr.std(),residual(A.mean(1)-row_shift).std())
print('Centered correction norm / retained norm',np.linalg.norm(center_shift),np.linalg.norm(s[:11]))
print('Head edit Frobenius norms',np.linalg.norm(delta1),np.linalg.norm(V2))
print('First-layer rowmean mean/std, before',A.mean(),A.mean(1).std(),'after',A0.mean(),A0.mean(1).std())
print('First-layer edit singular values',np.linalg.svd(delta1,compute_uv=False)[:14])
print('Unaffected output rows exactly unchanged',np.array_equal(C0[[4,5,9,11]],C[[4,5,9,11]]))
print('All submission entries finite',all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))
np.savez('/work/design_stats.npz',step=step,tau=tau,amplitude=amplitude,
         row_shift=row_shift,mask=mask,output_change=DC,
         original_rowmeans=A.mean(1),repaired_rowmeans=A0.mean(1))
