# WHY: Construct a merged GRU by a weight-derived invariant-subspace projection, and generate legal test inputs without running networks.
import numpy as np
D=np.load("/work/sources.npz")
L=np.load("/work/linear_joint.npz")
F,K,P=L["F"],L["K"],L["P"]
ev,U=np.linalg.eigh((P+P.T)/2)
U=U[:,np.argsort(ev)[::-1][:15]]
print("Controllability eigenvalues:", np.sort(ev)[::-1][:22])
print("Input projection residual:",np.linalg.norm(K-U@(U.T@K)))
print("Invariant-subspace residual:",np.linalg.norm(F@U-U@(U.T@F@U)))
print("Reduced spectral radius:",max(abs(np.linalg.eigvals(U.T@F@U))))
H=56; m=15; scale=1e-3
out=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),
         V=np.zeros((8,H)),c=np.r_[D["A_c"],D["B_c"]])
mem=np.arange(m)
out["b_ih"][mem]=100
out["b_ih"][H+mem]=-100
out["W_ih"][2*H+mem]=scale*(U.T@K[:,:8])
out["b_ih"][2*H+mem]=scale*(U.T@K[:,8])
out["W_hh"][np.ix_(2*H+mem,mem)]=U.T@F@U
for j,p in enumerate(["A","B"]):
    parts=np.load("/work/partition_"+p+".npz")
    q,u=parts["core"],parts["aux"]
    new=np.arange(m+15*j,m+15*(j+1))
    Up=U[49*j:49*(j+1)]
    for g in range(3):
        oldrows=g*64+q; newrows=g*H+new
        out["W_ih"][newrows]=D[p+"_W_ih"][oldrows]
        out["b_ih"][newrows]=D[p+"_b_ih"][oldrows]
        out["b_hh"][newrows]=D[p+"_b_hh"][oldrows]
        out["W_hh"][np.ix_(newrows,new)]=D[p+"_W_hh"][np.ix_(oldrows,q)]
        out["W_hh"][np.ix_(newrows,mem)]=D[p+"_W_hh"][np.ix_(oldrows,u)]@Up/scale
    out["V"][np.ix_(np.arange(4*j,4*j+4),mem)]=D[p+"_V"][:,u]@Up/scale
    out["V"][np.ix_(np.arange(4*j,4*j+4),new)]=D[p+"_V"][:,q]
np.savez("/work/merged_linear.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/projection.npz",U=U,scale=scale)
print("Candidate max magnitude:",max(np.max(np.abs(a)) for a in out.values()))

rng=np.random.default_rng(970031)
N,T=64,256
X=np.zeros((N,T,8))
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,T),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(t+length,T),6]=a
            X[i,t:min(t+length,T),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs_all.npy",X)
np.save("/work/inputs_first4.npy",X[:4])
