# WHY: Estimate a coupled two-layer correction from weight-only moments and test whether a nonlinear row-shift model is justified by those weights.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=6, suppress=True, linewidth=180)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w'])
lost=[0,1,2,4,5,6,8,10,11]; kept=[3,7,9]
a=A.mean(1); ac=a-a.mean()
q=B[kept].mean(0)-B[lost].mean(0); qc=q-q.mean()
m=B.mean(0)
slope=ac@(m-m.mean())/(ac@ac)
print("output column-mean slope on A row mean:",slope)
print("column-mean std",m.std(),"mean",m.mean())
print("symmetric-update beta estimate",-4*slope)
print("quantile bins: A mean, output column mean, contrast, count")
for ix in np.array_split(np.argsort(a),8):
    print(a[ix].mean(),m[ix].mean(),q[ix].mean(),len(ix))
beta=-4*slope
q0=qc-beta*ac
X=np.column_stack([np.ones(128),q0])
coef=np.linalg.lstsq(X,a,rcond=None)[0]
pred=X@coef
print("linear A shift coefficient",coef, "weight-stat residual std",np.std(a-pred))
print("q0 range",q0.min(),q0.max(),"std",q0.std())
print("linear residual correlations with group centroids")
G=np.array([B[g].mean(0) for g in [[0,3,5,8],[1,2,6,7],[4,9,10,11]]]);G-=G.mean(0)
print(G@(a-pred))
def fn(p):
    return p[0]+p[1]*np.tanh(q0/np.exp(p[2]))
fit=least_squares(lambda p:fn(p)-a,[a.mean(),.03,np.log(.08)],
                  bounds=([-0.03,0,np.log(.005)],[.03,2,np.log(5)]))
print("tanh parameters offset/amplitude/scale",fit.x[0],fit.x[1],np.exp(fit.x[2]))
print("linear SSE",np.sum((a-pred)**2),"tanh SSE",np.sum((a-fn(fit.x))**2))
print("linear AIC",128*np.log(np.mean((a-pred)**2))+2*2,
      "tanh AIC",128*np.log(np.mean((a-fn(fit.x))**2))+2*3)
print("q0 quantile bins: q0, a, linear residual")
for ix in np.array_split(np.argsort(q0),8):
    print(q0[ix].mean(),a[ix].mean(),(a-pred)[ix].mean())
# Compare bias drift with the per-row weight drift.
r=pred-pred.mean()
print("fc1 bias regression on inferred row shift",
      r@(W['fc1_b']-np.mean(W['fc1_b']))/(r@r))
print("fc2 contrast bias",np.mean(W['fc2_b'][kept])-np.mean(W['fc2_b'][lost]),
      "weight contrast mean",q.mean())
np.savez('/work/coupled_moments.npz', beta=beta,alpha=coef[1],q0=q0,row_shift=r,
         output_shift=q.mean()+beta*ac,tanh_parameters=fit.x)
