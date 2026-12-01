# WHY: Construct the candidate by folding a weight-derived linear camera inverse
# into conv1, with an exact BN1 correction for standardization and prior mean.
import numpy as np
S = np.load("/work/source_weights.npz")
K = S["conv1_w"].reshape(96,12)
v = S["bn1_var"]
pairs = [(a,b) for a in range(12) for b in range(a,12)]
D = np.stack([K[:,a]*K[:,b]*(1 if a==b else 2) for a,b in pairs],axis=1)
wt = 1/np.maximum(v,.01)
theta = np.linalg.lstsq(D*wt[:,None],v*wt,rcond=None)[0]
C = np.zeros((12,12))
for t,(a,b) in zip(theta,pairs):
    C[a,b]=C[b,a]=t
mu = np.linalg.lstsq(K,S["bn1_mean"],rcond=None)[0]
assert np.linalg.eigvalsh(C)[0] > 0
print("Full mean-equation RMS:",
      np.sqrt(np.mean((K@mu-S["bn1_mean"])**2)))
print("Inferred pixel means by color/site:\n",(.5+.25*mu).reshape(3,2,2))

M = np.zeros((12,12))
R = S["cam_resp"]
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[4*k+2*a+b,4*c+2*a+b]=R[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
O = M[active]
A = np.zeros((12,12))
A[:,active] = np.linalg.solve(O@C@O.T,O@C).T

# Standardized camera coordinates satisfy z = M*x + d.
d = 2*(M@np.ones(12)-np.ones(12))
offset = mu-A@(M@mu+d)
Knew = K@A
conv_offset = K@offset
out = {name: np.array(S[name],dtype=np.float64,copy=True)
       for name in S.files if name!="cam_resp"}
out["conv1_w"] = Knew.reshape(96,3,2,2)
out["bn1_mean"] = S["bn1_mean"]-conv_offset
np.savez("/work/answer.npz",**out)

Ce = C-A@M@C
Ce = (Ce+Ce.T)/2
vo = np.einsum("oi,ij,oj->o",K,C,K)
ve = np.einsum("oi,ij,oj->o",K,Ce,K)
print("Camera-consistency matrix error:",
      np.max(np.abs(O@A[:,active]-np.eye(len(active)))))
print("Camera-consistency offset error:",np.max(np.abs(M@offset+d)))
print("Posterior orthogonality error:",np.max(np.abs(Ce@M.T)))
print("Unrecoverable conv1 variance, aggregate:",ve.sum()/vo.sum())
print("Unrecoverable variance fraction quantiles:",
      np.quantile(ve/vo,[0,.25,.5,.75,1]))
print("Changed arrays:",[n for n in out if not np.array_equal(out[n],S[n])])
print("Submitted tensor count:",len(out))
print("Largest submitted magnitude:",max(np.abs(x).max() for x in out.values()))
np.savez("/work/final_design.npz",covariance=C,mean=mu,camera=M,
         reconstruction=A,offset=offset,error_covariance=Ce)
