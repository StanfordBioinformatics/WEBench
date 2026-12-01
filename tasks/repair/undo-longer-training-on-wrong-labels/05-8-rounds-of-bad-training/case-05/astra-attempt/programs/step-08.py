# WHY: Compare analytic inverse-trajectory edits using only alignment between two weight Grams.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]; R=P["R"]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
K=F@F.T
K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
off=np.triu_indices(128,1)
target=K[off];target=target-target.mean();target/=np.linalg.norm(target)
Q=np.asarray(W["mislabel_matrix"]).T-np.eye(12)
q=Q@np.ones(12)
B=np.linalg.lstsq(R.T,A,rcond=None)[0]
def make(alpha,tau):
    L=np.linalg.inv(np.eye(12)+alpha*Q)
    B0=L@(B-tau*q[:,None])
    return A+R.T@(B0-B)
def stats(Z):
    G=Z.T@Z
    G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
    v=G[off];v=v-v.mean();v/=np.linalg.norm(v)
    return float(v@target)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("Source correlation",stats(A))
print("Grid: rows alpha; columns tau=[0,.01,.02,.03,.04]")
for alpha in [0,.1,.2,.3,.4,.5,.6]:
    print(alpha,[round(stats(make(alpha,tau)),6) for tau in [0,.01,.02,.03,.04]])
def loss(x):return -stats(make(*x))
res=minimize(loss,[.25,.02],bounds=[(0,.65),(0,.06)],method="L-BFGS-B")
print("Best constrained weight-Gram alignment",res.x,-res.fun,res.message)
Z=make(*res.x)
print("Edit Frobenius norm",np.linalg.norm(Z-A),"source norm",np.linalg.norm(A))
print("Edit singular values",np.linalg.svd(Z-A,compute_uv=False)[:12])
print("New head singular values",np.linalg.svd(Z,compute_uv=False)[:16])
# Also test the identical weight-only criterion with independent gain and receiver demixing.
def make2(gain,mix,tau):
    B0=B-tau*q[:,None]
    B0=B0.copy()
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        B0[r]-=mix*B0[ii].sum(0)
        B0[ii]*=gain
    return A+R.T@(B0-B)
res2=minimize(lambda x:-stats(make2(*x)),[1.3,.3,.02],
              bounds=[(1,2),(0,1),(0,.06)],method="L-BFGS-B")
print("Independent gain/mix/DC weight alignment",res2.x,-res2.fun)
print("Independent edit norm",np.linalg.norm(make2(*res2.x)-A))
np.savez("/work/gram_trajectory.npz",alpha=res.x[0],tau=res.x[1],
         A_proposed=Z,R=R,B=B,free_parameters=res2.x,A_free=make2(*res2.x))
