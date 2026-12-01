# WHY: Construct a shared-state GRU by an analytic weight-only projection, bound linearized filter amplitudes, and generate inputs for EXECUTE.
import numpy as np
from scipy.linalg import block_diag
w=np.load("/work/sources.npz")
d=np.load("/work/linear_parts.npz")
j=np.load("/work/joint_linear.npz")
U=j["U"][:,:15]; F=j["F"]; G=j["G"]; b=j["b"]
Fr=U.T@F@U; Gr=U.T@G; br=U.T@b
print("15D invariance residual",np.linalg.norm(F@U-U@Fr))
print("input/bias residual",np.linalg.norm(np.column_stack([G,b])-U@(U.T@np.column_stack([G,b]))))
# Operator bounds over all inputs in [-1,1]^8, not a network execution.
M=G.copy(); bound=np.zeros(98)
for k in range(3000):
    bound+=np.sum(np.abs(M),axis=1)
    M=F@M
bias_bound=np.abs(np.linalg.solve(np.eye(98)-F,b))
print("linearized state absolute bounds, A and B:",
      (bound[:48]+bias_bound[:48]).min(),(bound[:48]+bias_bound[:48]).max(),
      (bound[48:]+bias_bound[48:]).min(),(bound[48:]+bias_bound[48:]).max())
H=72; alpha=1e-3
out={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.r_[w["A_c"],w["B_c"]]}
wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
lin=np.arange(30,45)
bi[1,lin]=-100.0  # z exactly zero under the stated tanh sigmoid.
wi[2,lin]=alpha*Gr
bi[2,lin]=alpha*br
wh[2][np.ix_(lin,lin)]=2*Fr  # constant reset gate = 1/2.
noff=0; loff=0
for p,oo in (("A",0),("B",4)):
    L=d[p+"_L"]; N=d[p+"_N"]; n=len(N); dest=np.arange(noff,noff+n)
    us=U[loff:loff+len(L)]/alpha
    swi=w[p+"_W_ih"].reshape(3,64,8)
    swh=w[p+"_W_hh"].reshape(3,64,64)
    sbi=w[p+"_b_ih"].reshape(3,64)
    sbh=w[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,dest]=swi[g,N]
        bi[g,dest]=sbi[g,N]; bh[g,dest]=sbh[g,N]
        wh[g][np.ix_(dest,dest)]=swh[g][np.ix_(N,N)]
        wh[g][np.ix_(dest,lin)]=swh[g][np.ix_(N,L)]@us
    out["V"][oo:oo+4,dest]=w[p+"_V"][:,N]
    out["V"][oo:oo+4,lin]=w[p+"_V"][:,L]@us
    noff+=n; loff+=len(L)
np.savez("/work/shared_linear.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/shared_projection.npz",U=U,Fr=Fr,Gr=Gr,br=br,alpha=alpha)
# Independent draws from the public input law; no networks are evaluated here.
rng=np.random.default_rng(713407)
X=np.zeros((160,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            mode=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=mode*a
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",X)
np.save("/work/inputs_first5.npy",X[:5])
print("Saved first candidate. Largest parameter:",max(np.max(np.abs(a)) for a in out.values()))
