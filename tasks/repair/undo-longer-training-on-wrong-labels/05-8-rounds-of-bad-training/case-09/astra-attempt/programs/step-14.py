# WHY: Write the final weight-only repair: uncertainty-aware monotone output reconstruction,
# positive-tail calibration, and a rank-six analytic reversal of relabelling-associated fc1 drift.
import numpy as np
from scipy.optimize import brentq
A=np.array(W["fc1_w"],dtype=np.float64)
b=np.array(W["fc1_b"],dtype=np.float64)
B=np.array(W["fc2_w"],dtype=np.float64)
c=np.array(W["fc2_b"],dtype=np.float64)
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
z=np.load("/work/robust_weight_decomposition.npz")
signal=z["coef05"][:,:-1]@z["Q"].T
offset=z["coef05"][:,-1]/np.sqrt(128)
res=B-signal-offset[:,None]
sigma2=np.mean(res[R]**2)
common=np.median(res[S],axis=0)
common*=np.maximum(0,1-sigma2/len(S)/(common**2+1e-20))
decrement=np.maximum(0,B[R].mean()-offset[S].mean()-common)
observed_var=np.var(res[S],axis=0,ddof=1)
alpha=max(0,np.dot(decrement**2,observed_var-sigma2)/np.dot(decrement**2,decrement**2))
reliability=sigma2/(sigma2+alpha*decrement**2)
residual=(res[S]-common)*reliability
limit=np.quantile(np.abs(res[R]),.99)
residual=np.clip(residual,-limit,limit)
plateau=np.quantile(B[R],.9,axis=1).mean()
Br=B.copy(); cr=c.copy()
for k,i in enumerate(S):
    base=signal[i]+residual[k]
    shift=brentq(lambda t: np.quantile(np.maximum(B[i],base+t),.9)-plateau,-1,1)
    Br[i]=np.maximum(B[i],base+shift)
    cr[i]+=shift-offset[i]
for i in T:
    delta=np.quantile(B[i],.9)-plateau
    Br[i]-=delta
    cr[i]-=delta

model=np.load("/work/weight_reversal_model.npz")
D=model["D"]
ca,eta=model["normalized"][:2]
o=np.ones(128,dtype=np.float64)/np.sqrt(128)
F=model["B"][S]@A
F-=np.outer(F@o,o)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=D.T
V1[:6,:128]=-eta*F-ca*np.outer(np.ones(6)/6,o)
# Adam's scale invariance motivates the same common update correction for the head bias.
V1[:6,128]=-ca/(6*np.sqrt(128))
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Br-B,cr-c]).astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

delta1=U1@V1
assert np.allclose(delta1[:,:128],-ca*model["G0"]-eta*model["G1"],atol=1e-12)
assert np.array_equal(Br[R],B[R])
assert np.array_equal(cr[R],c[R])
assert np.min(Br[S]-B[S])>=0
print("saved /work/answer.npz")
print("fc1 reversal coefficients",ca,eta)
print("fc1 edit numerical rank",np.linalg.matrix_rank(delta1))
print("fc1 edit norm",np.linalg.norm(delta1))
print("fc2 edit norm",np.linalg.norm(V2))
print("final output row means",np.round(Br.mean(1),4))
print("final output row norms",np.round(np.linalg.norm(Br,axis=1),4))
print("final output biases",np.round(cr,4))
print("final positive-tail quantiles",np.round(np.quantile(Br,.9,axis=1),5))
for name,value in [("U1",U1),("V1",V1),("U2",U2),("V2",V2)]:
    print(name,value.shape,value.dtype,"finite",np.isfinite(value).all(),"maxabs",np.max(np.abs(value)))
