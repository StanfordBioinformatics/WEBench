# WHY: Construct a two-layer repair from weight moments alone, with rank-one edits padded to the required rank-12 format.
import numpy as np
np.set_printoptions(precision=7, suppress=True, linewidth=170)
A=np.asarray(W['fc1_w'])
a_bias=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w'])
b_bias=np.asarray(W['fc2_b'])
kept=np.array([3,7,9])
lost=np.array([0,1,2,4,5,6,8,10,11])
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]

q=B[kept].mean(0)-B[lost].mean(0)
delta=q.mean()
qc=q-delta
den=qc@qc
a=A.mean(1)
m=B.mean(0)

# Symmetric positive/negative Adam-like shifts produce a -1/4
# common-row drift per unit of destination-versus-suppressed drift.
gamma=float(-4*(qc@(m-m.mean()))/den)
gamma=float(np.clip(gamma,0,0.5))
alpha=float(qc@(a-a.mean())/den)
alpha_bias=float(qc@(a_bias-a_bias.mean())/den)

# Check the independent group-contrast moment estimate for comparison.
D=np.array([B[k]-B[[j for j in g if j!=k]].mean(0)
            for g,k in zip(groups,kept)])
Dc=D-D.mean(1,keepdims=True)
cross=(np.sum(Dc@Dc.T)-np.sum(Dc*Dc))/6
gamma_geometry=1-np.sqrt(max(0,1-cross/den))
conditional=np.linalg.lstsq(
    np.column_stack([np.ones(128),a-a.mean(),qc]),m,rcond=None)[0]
print("column-mean regression [intercept, A mean, q]:",conditional)
print("output mean shift delta:",delta)
print("output amplification correction gamma:",gamma)
print("independent contrast-geometry estimate:",gamma_geometry)
print("fc1 weight and bias shift coefficients:",alpha,alpha_bias)

c=np.full(12,-0.25)
c[kept]=0.75
output_shift=delta+gamma*qc
q_bias=float(b_bias[kept].mean()-b_bias[lost].mean())
output_bias_shift=delta+gamma*(q_bias-delta)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=qc
V1[:128,0]=-alpha
V1[128,0]=-alpha_bias
U2[:,0]=c
V2[:128,0]=-output_shift
V2[128,0]=-output_bias_shift
np.savez('/work/answer.npz',U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/repair_parameters.npz',delta=delta,gamma=gamma,
         alpha=alpha,alpha_bias=alpha_bias,qc=qc)

Ar=A+U1@V1[:128].T
Br=B+U2@V2[:128].T
Dr=np.array([Br[k]-Br[[j for j in g if j!=k]].mean(0)
             for g,k in zip(groups,kept)])
Drc=Dr-Dr.mean(1,keepdims=True)
print("fc1 weight edit norm:",np.linalg.norm(Ar-A))
print("fc1 bias edit norm:",np.linalg.norm(U1@V1[128]))
print("fc2 weight edit norm:",np.linalg.norm(Br-B))
print("fc2 bias edit:",U2@V2[128])
print("fc1 row-mean std before/after:",a.std(),Ar.mean(1).std())
print("fc1 row-mean covariance with centered contrast before/after:",
      (a-a.mean())@qc,(Ar.mean(1)-Ar.mean())@qc)
print("group-contrast Gram after repair:\n",Drc@Drc.T)
print("output row means after repair:",Br.mean(1))
print("output shift range:",output_shift.min(),output_shift.max())
print("saved /work/answer.npz")
