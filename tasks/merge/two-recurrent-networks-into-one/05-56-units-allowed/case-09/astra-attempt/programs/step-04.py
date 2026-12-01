# WHY: Construct a shared 16-state linear realization from weights, preserve all nonlinear units,
# and generate inputs solely for permitted EXECUTE validation.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz")
J=np.load("/work/joint_lyap.npz")
e,U=la.eigh((J["P"]+J["P"].T)/2)
U=U[:,-16:][:,::-1]
F=J["F"]; G=J["G"]
Fr=U.T@F@U; Gr=U.T@G
print("relative invariant residual",la.norm(F@U-U@Fr)/la.norm(F@U))
print("relative drive residual",la.norm(G-U@Gr)/la.norm(G))
print("reduced spectral radius",max(abs(la.eigvals(Fr))))
H=56; scale=.05
N={"W_ih":np.zeros((3*H,8)),"W_hh":np.zeros((3*H,H)),
   "b_ih":np.zeros(3*H),"b_hh":np.zeros(3*H),
   "V":np.zeros((8,H)),"c":np.r_[S["A_c"],S["B_c"]].copy()}
N["b_ih"][:16]=40
N["b_ih"][H:H+16]=-40
N["W_hh"][2*H:2*H+16,:16]=Fr
N["W_ih"][2*H:2*H+16]=scale*Gr[:,:8]
N["b_ih"][2*H:2*H+16]=scale*Gr[:,8]
offset=16; lstart=0
for p,outstart in [("A",0),("B",4)]:
    I=np.load("/work/"+p+"_indices.npz"); lin=I["lin"]; non=I["non"]
    ih=S[p+"_W_ih"].reshape(3,64,8); hh=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    P=U[lstart:lstart+len(lin)]/scale
    dest=np.arange(offset,offset+len(non))
    for gate in range(3):
        rows=gate*H+dest
        N["W_ih"][rows]=ih[gate,non]
        N["b_ih"][rows]=bi[gate,non]
        N["b_hh"][rows]=bh[gate,non]
        N["W_hh"][np.ix_(rows,np.arange(16))]=hh[gate][np.ix_(non,lin)]@P
        N["W_hh"][np.ix_(rows,dest)]=hh[gate][np.ix_(non,non)]
    N["V"][outstart:outstart+4,:16]=S[p+"_V"][:,lin]@P
    N["V"][np.ix_(np.arange(outstart,outstart+4),dest)]=S[p+"_V"][:,non]
    offset+=len(non); lstart+=len(lin)
np.savez("/work/linear_shared.npz",**N)
np.savez("/work/answer.npz",**N)
np.savez("/work/shared_basis.npz",U=U,Fr=Fr,Gr=Gr,scale=np.array(scale))
print("active units",offset,"max weight",max(np.max(np.abs(a)) for a in N.values()))
rng=np.random.default_rng(827591)
X=np.zeros((64,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            other=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=amp
            X[i,t:min(t+length,256),7]=amp*other
            t+=length
        else:
            t+=1
np.save("/work/inputs64.npy",X)
for batch in range(13):
    np.save(f"/work/inputs5_{batch}.npy",X[5*batch:min(5*batch+5,len(X))])
np.save("/work/inputs_first4.npy",X[:4])
