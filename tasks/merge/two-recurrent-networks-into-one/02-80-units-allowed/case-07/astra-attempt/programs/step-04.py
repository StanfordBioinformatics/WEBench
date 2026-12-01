# WHY: Construct candidates using invariant-subspace reduction and weight-derived coordinate maps; generate test inputs without running networks.
import numpy as np, scipy.linalg as la
from pathlib import Path
D=np.load("/work/sources.npz"); Ld=np.load("/work/linear_blocks.npz")
bases={}
for p in ["A","B"]:
    F,G,q=[Ld[p+"_"+k] for k in ["F","G","q"]]
    P=la.solve_discrete_lyapunov(F,np.c_[G,q]@np.c_[G,q].T)
    e,U=la.eigh(P); U=U[:,-16:]
    bases[p]=U
    print(p,"invariance residual",la.norm(F@U-U@(U.T@F@U)),
          "forcing residual",la.norm(np.c_[G,q]-U@U.T@np.c_[G,q]))
np.savez("/work/bases.npz",**bases)
def blank():
    return dict(W_ih=np.zeros((240,8)),W_hh=np.zeros((240,80)),
                b_ih=np.zeros(240),b_hh=np.zeros(240),V=np.zeros((8,80)),c=np.r_[D["A_c"],D["B_c"]])
def put_nonlinear(net,p,newN,corecols,T):
    N,L=[Ld[p+"_"+k] for k in ["N","L"]]
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        rows=80*g+newN
        net["W_ih"][rows]=I[g,N]
        net["W_hh"][np.ix_(rows,newN)]=R[g][np.ix_(N,N)]
        net["W_hh"][np.ix_(rows,corecols)]=R[g][np.ix_(N,L)]@T
        net["b_ih"][rows]=bi[g,N]; net["b_hh"][rows]=bh[g,N]
    out=np.arange(4)+(0 if p=="A" else 4)
    net["V"][np.ix_(out,newN)]=D[p+"_V"][:,N]
    net["V"][np.ix_(out,corecols)]=D[p+"_V"][:,L]@T
def put_physical_core(net,p,cols,sel,T):
    L=Ld[p+"_L"]; units=L[sel]
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        rows=80*g+cols
        net["W_ih"][rows]=I[g,units]
        net["W_hh"][np.ix_(rows,cols)]=R[g][np.ix_(units,L)]@T
        net["b_ih"][rows]=bi[g,units];net["b_hh"][rows]=bh[g,units]
# Tangent-model candidate, 61 active units.
net=blank(); offset=0; scale=.01
for p in ["A","B"]:
    U=bases[p]; F,G,q=[Ld[p+"_"+k] for k in ["F","G","q"]]
    cols=np.arange(offset,offset+16); newN=np.arange(offset+16,offset+16+len(Ld[p+"_N"]))
    net["b_ih"][cols]=40;net["b_ih"][80+cols]=-40
    net["W_ih"][160+cols]=scale*U.T@G
    net["W_hh"][np.ix_(160+cols,cols)]=U.T@F@U
    net["b_ih"][160+cols]=scale*U.T@q
    put_nonlinear(net,p,newN,cols,U/scale)
    offset=int(newN[-1]+1)
np.savez("/work/tangent.npz",**net)
# Oversampled physical coordinates, total 80 units.
net=blank(); offset=0
for p,count in [("A",26),("B",25)]:
    U=bases[p]; _,_,piv=la.qr(U.T,pivoting=True,mode="economic")
    sel=list(piv[:16])
    while len(sel)<count:
        inv=la.inv(U[sel].T@U[sel])
        choices=[i for i in range(len(U)) if i not in sel]
        # Determinant-gain selection, based solely on the weight-derived subspace.
        sel.append(max(choices,key=lambda i: float(U[i]@inv@U[i])))
    sel=np.array(sel); T=U@la.pinv(U[sel])
    cols=np.arange(offset,offset+count); newN=np.arange(offset+count,offset+count+len(Ld[p+"_N"]))
    put_physical_core(net,p,cols,sel,T)
    put_nonlinear(net,p,newN,cols,T)
    print("selected",p,sel,"condition",np.linalg.cond(U[sel]))
    offset=int(newN[-1]+1)
np.savez("/work/physical.npz",**net)
# Cross-source maps from the shared forced linear dynamics (Sylvester equation).
Fa,Fb=Ld["A_F"],Ld["B_F"]
Ba=np.c_[Ld["A_G"],Ld["A_q"]]; Bb=np.c_[Ld["B_G"],Ld["B_q"]]
# Cross Gramian X = Fa X Fb^T + Ba Bb^T, solved algebraically.
X=la.solve(np.eye(Fa.shape[0]*Fb.shape[0])-np.kron(Fb,Fa),
           (Ba@Bb.T).ravel(order="F")).reshape((len(Fa),len(Fb)),order="F")
Pa=la.solve_discrete_lyapunov(Fa,Ba@Ba.T);Pb=la.solve_discrete_lyapunov(Fb,Bb@Bb.T)
maps={("A","B"):X.T@la.pinv(Pa,rtol=1e-10),
      ("B","A"):X@la.pinv(Pb,rtol=1e-10)}
for keeper,other in [("A","B"),("B","A")]:
    net=blank(); count=len(Ld[keeper+"_L"]);cols=np.arange(count)
    put_physical_core(net,keeper,cols,np.arange(count),np.eye(count))
    offset=count
    for p in ["A","B"]:
        newN=np.arange(offset,offset+len(Ld[p+"_N"]))
        T=np.eye(count) if p==keeper else maps[(keeper,other)]
        put_nonlinear(net,p,newN,cols,T)
        offset=int(newN[-1]+1)
    T=maps[(keeper,other)]
    print("keep",keeper,"map force residual",la.norm(T@np.c_[Ld[keeper+"_G"],Ld[keeper+"_q"]]-np.c_[Ld[other+"_G"],Ld[other+"_q"]]))
    np.savez("/work/keep"+keeper+".npz",**net)
# Exact public input law; independent channel segmentations.
def generate(n,seed):
    rng=np.random.default_rng(seed); x=np.zeros((n,256,8))
    pulsevals=np.r_[np.arange(-64,-31),np.arange(32,65)]
    for s in range(n):
        for ch in range(3):
            t=0
            while t<256:
                ell=int(rng.integers(8,49));v=int(rng.integers(-64,65))
                x[s,t:min(t+ell,256),ch]=v/64;t+=ell
        for ch in range(3,6):
            a=int(rng.integers(16,65));x[s,:,ch]=rng.integers(-a,a+1,256)/64
        t=0
        while t<256:
            if rng.random()<1/24:
                ell=int(rng.integers(1,4)); a=float(rng.choice(pulsevals))/64
                v=rng.random(); b=a if v<.5 else (-a if v<.75 else 0)
                x[s,t:min(t+ell,256),6]=a;x[s,t:min(t+ell,256),7]=b;t+=ell
            else:t+=1
    return x
np.save("/work/test5.npy",generate(5,681431))
np.save("/work/test16.npy",generate(16,193172))
Path("/work/design_notes.txt").write_text("tangent: sixteen reachable linearized coordinates per source, 29 unchanged nonlinear units. physical: weight-only pivoted-QR and determinant-gain coordinate sampling, 26+25 cores. keepA/keepB: retain one full autonomous core and use a weight-derived cross-Gramian map for the other. All designs built before any EXECUTE.")
print("candidates built")
