# WHY: Construct an analytic weight-only merge from the joint reachable subspace, copying all nonlinear units and suppressing tanh distortion in the shared linear realization.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
S=np.load("/work/sources.npz"); D=np.load("/work/structure.npz"); Gs=np.load("/work/gramians.npz")
M=block_diag(D["A_M"],D["B_M"])
G=np.vstack([Gs["A_G"],Gs["B_G"]])
P=solve_discrete_lyapunov(M,G@G.T)
e,Q=np.linalg.eigh((P+P.T)/2)
order=np.argsort(e)[::-1]; e=e[order]; Q=Q[:,order]
print("joint controllability eigenvalues",e[:40])
rank=int(np.sum(e>e[0]*1e-11))
print("reachable rank",rank)
Q=Q[:,:rank]
F=Q.T@M@Q; J=Q.T@G
print("relative coefficient residuals",
      np.linalg.norm(M@Q-Q@F)/np.linalg.norm(M@Q),
      np.linalg.norm(G-Q@J)/np.linalg.norm(G))
assert rank+len(D["A_non"])+len(D["B_non"])<=80
scale=1e-4
H=80
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
bi[1,:rank]=-50.
wi[2,:rank]=scale*J[:,:8]
bi[2,:rank]=scale*J[:,8]
wh[2,:rank,:rank]=2*F
pos=rank; linpos=0
for p,opos in [("A",0),("B",4)]:
    lin=D[p+"_lin"]; non=D[p+"_non"]; nn=len(non)
    decoder=Q[linpos:linpos+len(lin)]/scale
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    wi[:,pos:pos+nn]=I[:,non]
    bi[:,pos:pos+nn]=S[p+"_b_ih"].reshape(3,64)[:,non]
    bh[:,pos:pos+nn]=S[p+"_b_hh"].reshape(3,64)[:,non]
    wh[:,pos:pos+nn,:rank]=R[:,non][:,:,lin]@decoder
    wh[:,pos:pos+nn,pos:pos+nn]=R[:,non][:,:,non]
    V[opos:opos+4,:rank]=S[p+"_V"][:,lin]@decoder
    V[opos:opos+4,pos:pos+nn]=S[p+"_V"][:,non]
    pos+=nn; linpos+=len(lin)
arrays=dict(W_ih=wi.reshape(240,8),W_hh=wh.reshape(240,80),
            b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[S["A_c"],S["B_c"]])
for path in ("/work/linear_merge.npz","/work/answer.npz"):
    np.savez(path,**arrays)
np.savez("/work/shared_linear.npz",Q=Q,F=F,J=J,scale=scale)
print("active units",pos,"max parameter",max(np.max(np.abs(a)) for a in arrays.values()))
# Generate sequences from the public input law, without evaluating any network.
rng=np.random.default_rng(720713)
X=np.zeros((32,256,8),dtype=np.float64)
for k in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[k,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[k,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            mult=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[k,t:min(t+length,256),6]=amp
            X[k,t:min(t+length,256),7]=mult*amp
            t+=length
        else:
            t+=1
np.save("/work/inputs32.npy",X)
for i in range(8):
    np.save(f"/work/inputs_{i}.npy",X[4*i:4*i+4])
