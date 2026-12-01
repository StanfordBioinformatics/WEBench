# WHY: Audit the chosen weights and algebraic approximation; all calculations use weights and stored BN parameters only.
import numpy as np,sys
from scipy.special import ndtr
sys.path.insert(0,"/work")
from pooled_tensor import PooledTensorObjective
from tensor_factor import D,U,CS,TS,coeff,mean_coeff
W=np.load("/work/source_weights.npz")
ans=np.load("/work/answer.npz")
for key in ans.files:
    x=ans[key]
    print(key,x.shape,x.dtype,"finite",np.isfinite(x).all(),"maxabs",float(np.max(np.abs(x))))
state=np.load("/work/best_tensor_state.npz")["x"]
obj=PooledTensorObjective(N=12)
loss,B,theta,C,mc=obj.evaluate(state,False)
print("source-combination row L1 norms",np.quantile(np.sum(np.abs(B),axis=1),[0,.5,1]))
print("source-combination coefficients range",B.min(),B.max())
print("fc1 bias change norm",np.linalg.norm(ans["fc1_b"]-W["fc1_b"]))
source_linear=(D["F"]*coeff(TS,1)[:,0][None,:])@D["A"]
slopes=np.zeros(24)
for mw,G0,shifts in obj.gs:
    sig=np.sqrt(np.einsum("ij,jk,ik->i",B,G0,B))
    print("prototype metric standard deviations",np.quantile(sig,[0,.1,.5,.9,1]))
    slopes+=mw*ndtr(theta/sig)
candidate_linear=(C*slopes[None,:])@ans["conv6_w"].reshape(24,-1)
for name,Q in [("fc1",np.eye(128)),("fc2_composed",D["G"])]:
    den=np.linalg.norm(Q@source_linear)
    err=np.linalg.norm(Q@(candidate_linear-source_linear))
    print(name,"relative Frobenius discrepancy of first-order weight maps",err/den)
# Boundary variation from a BN-derived mean statistic; this is a weight/statistic contraction, not an image evaluation.
g5=W["bn5_gamma"]; t5=W["bn5_beta"]/g5
mean5=g5*mean_coeff(t5)
kernel_mean=np.einsum("ick,c->ik",D["A"].reshape(128,128,7),mean5)
position_sums=[]
for y in range(8):
    valid=[k for k in range(7) if 0<=y+k-3<8]
    position_sums.append(kernel_mean[:,valid].sum(axis=1))
position_sums=np.stack(position_sums,axis=1)
boundary_variation=position_sums-position_sums.mean(axis=1,keepdims=True)
print("boundary mean-variation RMS / BN6 gamma",
      np.quantile(np.sqrt(np.mean(boundary_variation**2,axis=1))/D["gamma"],[0,.1,.5,.9,1]))
print("BN6 global mean consistency RMS (normalized)",
      np.sqrt(np.mean(((D["b"]+position_sums.mean(axis=1)-D["beta"])/D["gamma"])**2)))
print("answer bytes",__import__("os").path.getsize("/work/answer.npz"))
