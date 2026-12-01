# WHY: Estimate physical rotation/gain parameters from covariance summaries only; no classifier outputs or activations are computed.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]; pairs=D["planes"].astype(int)
K=np.linalg.inv(C)
lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def make_A(v):
    A=np.zeros((12,12))
    for b,ij in enumerate(pairs):
        t=v[b]; g=np.exp(v[6+b])
        A[np.ix_(ij,ij)]=g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A
t0=[]; l0=[]
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    ec,vc=np.linalg.eigh(cb); es,vs=np.linalg.eigh(sb)
    t=np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])
    t=(t+np.pi/2)%np.pi-np.pi/2
    l=.5*np.log(np.trace(np.linalg.solve(cb,make_A(np.r_[np.zeros(6),np.zeros(6)])[np.ix_(ij,ij)]@sb))/2) # replaced below
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    l=.5*np.log(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    t0.append(np.clip(t,-lim,lim)); l0.append(np.clip(l,-.4,.4))
    print("pair",b,ij,"eigenvalues",ec,es,"angle(deg)",np.degrees(t),"log gain",l)
v0=np.r_[t0,l0]
def objective(v):
    A=make_A(v); B=np.linalg.inv(A)
    T=B@S@B.T
    f=np.sum(K*T.T)+4*np.sum(v[6:])
    grad=np.empty(12)
    for b,ij in enumerate(pairs):
        H=np.zeros((12,12)); H[np.ix_(ij,ij)]=-J
        grad[b]=np.sum(K*(H@T+T@H.T).T)
        H=np.zeros((12,12)); H[ij,ij]=-1
        grad[6+b]=4+np.sum(K*(H@T+T@H.T).T)
    return f,grad
r=minimize(objective,v0,jac=True,method="L-BFGS-B",bounds=[(-lim,lim)]*6+[(-.4,.4)]*6,
           options={"ftol":1e-14,"gtol":1e-10,"maxiter":2000})
v=r.x; A=make_A(v); beta=m-A@mu
np.set_printoptions(precision=7,suppress=True)
print("optimizer:",r.success,r.message,"objective:",r.fun)
print("pair-only theta(deg):",np.degrees(v0[:6]))
print("full-cov theta(deg):",np.degrees(v[:6]))
print("pair-only logg:",v0[6:])
print("full-cov logg:",v[6:])
print("implied beta:",beta)
print("offset bound excess:",np.maximum(np.abs(beta)-1.5,0))
print("source-whitened moment eigenvalues:",np.linalg.eigvalsh(D["P"]@np.linalg.solve(A,S)@np.linalg.inv(A).T@D["P"].T))
np.savez("/work/calibration_initial.npz",v=v,v_pair=v0,A=A,beta=beta)
out={k:D[k].copy() for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=m.copy()
out["P"]=D["P"]@np.linalg.inv(A)
np.savez("/work/candidate_mle.npz",**out)
