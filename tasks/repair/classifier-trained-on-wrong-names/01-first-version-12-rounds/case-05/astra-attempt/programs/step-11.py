# WHY: Write the weight-derived low-rank repair and verify numerical/rank properties without running the network.
import numpy as np

A=np.asarray(W["fc1_w"],dtype=np.float64).copy()
a=np.asarray(W["fc1_b"],dtype=np.float64).copy()
F=np.c_[W["fc2_w"],W["fc2_b"]].astype(np.float64)
prior=np.load("/work/conditional_prior.npz")
shift=prior["shift_4"].copy()
shrink=float(prior["shrink_4"])

# Protect near-initialization-scale, negatively gated rows.
n=128
rowmean=A.mean(1)
energy=np.sum((A-rowmean[:,None])**2,axis=1)
initial_energy=(n-1)/(3*n)
initial_variance=((n-1)**2/n)*(1/(5*n*n)-(n-3)/(n-1)/(9*n*n))
confidence=np.clip((energy-initial_energy)/(3*np.sqrt(initial_variance)),0.0,1.0)
confidence[rowmean>=0.0]=1.0
shift=shift*confidence

# Common incoming-weight correction; include the corresponding small bias correction.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-shrink*shift
V1[:,0]=1/np.sqrt(128)
Aaug=np.c_[A,a]+U1@V1.T

# Center the two label-status populations, preserving all within-status contrasts.
dead=np.array([0,7,10,2,3,11,1,4,9])
live=np.array([5,8,6])
C=F.copy()
C[dead]-=F[dead].mean(0)
C[live]-=F[live].mean(0)
q=F[live].mean(0)-F[dead].mean(0)
mu=F.mean(0)
u=mu/np.linalg.norm(mu)
v=np.r_[shift,0.0]
v-=u*(u@v)
v/=np.linalg.norm(v)
q_repaired=q-u*(u@q)-v*(v@q)
status=np.full(12,-0.25)
status[live]=0.75

# Retain the healthy-looking status residual; conservatively shrink row-varying gauge drift.
Fnew=C-0.5*np.outer(C@u,u)+np.outer(status,q_repaired)
delta2=Fnew-F
U2=np.eye(12,dtype=np.float64)
V2=delta2.T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
assert all(np.isfinite(z).all() for z in [U1,V1,U2,V2,Aaug,Fnew])
assert np.linalg.matrix_rank(D1,tol=1e-10)<=12
assert np.linalg.matrix_rank(D2,tol=1e-10)<=12
print("shapes/dtypes",[(k,z.shape,str(z.dtype)) for k,z in
                      [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]])
print("submitted numbers",U1.size+V1.size+U2.size+V2.size)
print("edit ranks",np.linalg.matrix_rank(D1,tol=1e-10),np.linalg.matrix_rank(D2,tol=1e-10))
print("edit norms",np.linalg.norm(D1),np.linalg.norm(D2))
print("partially protected units",int(np.sum(confidence<1)))
print("new first-layer row-mean mean/std",Aaug[:,:128].mean(),Aaug[:,:128].mean(1).std())
print("retained status contrast norm",np.linalg.norm(q_repaired))

# Whole-domain absolute bounds, not evaluation at any particular input.
bounds=np.full(3,100.0)
for layer in range(1,7):
    K=np.asarray(W[f"conv{layer}_w"])
    b=np.asarray(W[f"conv{layer}_b"])
    if layer==4:
        conv_bound=np.empty(96)
        for group in range(4):
            sl=slice(group*24,(group+1)*24)
            conv_bound[sl]=np.abs(K[sl]).sum((2,3))@bounds[sl]+np.abs(b[sl])
        bounds=bounds+conv_bound
    else:
        bounds=np.abs(K).sum((2,3))@bounds+np.abs(b)
    print("domain bound after conv",layer,float(bounds.max()))
# Attention is a convex combination of the 64 feature positions.
attention_score_bound=float(np.abs(W["attn_q"])@bounds)
hidden_bound=np.abs(Aaug[:,:128])@bounds+np.abs(Aaug[:,128])
logit_bound=np.abs(Fnew[:,:128])@hidden_bound+np.abs(Fnew[:,128])
print("attention-score absolute bound",attention_score_bound)
print("logit absolute bound",float(logit_bound.max()))
assert logit_bound.max()<np.finfo(np.float32).max/1000
np.savez("/work/repair_design_stats.npz",
         confidence=confidence,shift=shift,shrink=np.array(shrink),
         status_contrast=q_repaired,logit_bound=logit_bound)
