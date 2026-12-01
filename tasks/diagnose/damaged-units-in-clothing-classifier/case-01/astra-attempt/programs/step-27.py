# WHY: final_weight_reconstruction — construct a weight-only repair and preserve every unflagged parameter exactly.
import numpy as np
D=np.load("/work/source.npz")
A=D["W1"]; b=D["b1"]; B=D["W2"]
z=np.array([3,7,11]); g=np.array([i for i in range(12) if i not in z])
n=np.linalg.norm(A,axis=1); X=A/n[:,None]
H=B.T@B; H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
G=X@X.T
T=np.linalg.solve(H[np.ix_(g,g)],H[np.ix_(g,z)]).T
F=G[np.ix_(z,g)]
P=np.linalg.solve(G[np.ix_(g,g)]+1e-8*np.eye(9),F.T).T
desired=T@G[np.ix_(g,g)]
DC=np.linalg.solve(F@F.T+.01*np.eye(3),(desired@F.T).T).T
alpha=.7775372744480266
gamma=.2761850661597933
coef=np.zeros((3,12),dtype=np.float64)
coef[:,g]=alpha*T-gamma*DC@P
coef[:,z]=gamma*DC
pred=coef@X
target_norm=float(np.median(n[g]))
target_mean=float(.9225088661424216*A[g].mean())
center=pred-pred.mean(axis=1,keepdims=True)
gain=np.sqrt(target_norm**2-784*target_mean**2)/np.linalg.norm(center,axis=1)
repaired=gain[:,None]*center+target_mean
repaired_b=gain*(coef@(b/n))
outA=A.copy(); outb=b.copy()
outA[z]=repaired; outb[z]=repaired_b
mask=np.zeros(12,dtype=np.float64); mask[z]=1.
np.savez("/work/answer.npz",corrupt_mask=mask,W1=outA.astype(np.float64),b1=outb.astype(np.float64))
assert np.array_equal(outA[g],A[g]) and np.array_equal(outb[g],b[g])
assert mask.sum()==3 and np.isfinite(outA).all() and np.isfinite(outb).all()
print("flagged units",z.tolist())
print("repaired row norms",np.linalg.norm(outA[z],axis=1))
print("repaired row means",outA[z].mean(axis=1))
print("repaired biases",outb[z])
print("unflagged weights and biases bitwise unchanged:",True)
print("file keys",np.load("/work/answer.npz").files)
