# WHY: Construct two 44-unit GRUs by analytic linearization and weight-only balanced projection;
# generate independent validation inputs without running any network.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
S=np.load("/work/sources.npz"); D=np.load("/work/linear_structure.npz")
F,G,C,R=D["F"],D["G"],D["C"],D["R"]
ev,U=np.linalg.eigh((R+R.T)/2)
Q=U[:,-16:]
f=Q.T@F@Q; g=Q.T@G; c=C@Q
print("reachable residuals",np.linalg.norm(F@Q-Q@f),np.linalg.norm(G-Q@g))
O=solve_discrete_lyapunov(f.T,c.T@c); O=(O+O.T)/2
P0=solve_discrete_lyapunov(f,g@g.T)

# Stationary input autocovariances, derived from the stated segment/pulse law.
covs=[]
m=np.arange(16,65)
var_noise=np.mean(m*(m+1))/(3*64**2)
amp2=np.mean(np.arange(32,65,dtype=float)**2)/64**2
for k in range(48):
    cov=np.zeros((9,9))
    cov[np.arange(3),np.arange(3)]=(65/192)*np.mean(np.maximum(np.arange(8,49)-k,0))/28
    if k==0:
        cov[np.arange(3,6),np.arange(3,6)]=var_noise
        cov[8,8]=16.0  # Preserve the affine-drive column conservatively.
    pc=np.mean(np.maximum(np.arange(1,4)-k,0))/25
    cov[6:8,6:8]=pc*amp2*np.array([[1,.25],[.25,.75]])
    covs.append(cov)
qe=g@covs[0]@g.T
fk=np.eye(16)
for k in range(1,48):
    fk=fk@f
    term=fk@g@covs[k]@g.T
    qe+=term+term.T
Pcol=solve_discrete_lyapunov(f,qe)

def balance(P):
    e,u=np.linalg.eigh((P+P.T)/2)
    L=u@np.diag(np.sqrt(np.maximum(e,0)))
    e,v=np.linalg.eigh((L.T@O@L+L.T@O.T@L)/2)
    order=np.argsort(e)[::-1]; e=e[order]; v=v[:,order]
    hsv=np.sqrt(np.maximum(e,0))
    T=L@v@np.diag(1/np.sqrt(hsv))
    Ti=np.linalg.inv(T)
    return T,Ti,hsv

saved={"Q":Q,"f":f,"g":g,"c":c,"Pcol":Pcol,"O":O}
for name,P in [("balanced",P0),("colored",Pcol)]:
    T,Ti,hsv=balance(P)
    enc=Ti[:15]@Q.T
    dec=Q@T[:,:15]
    fr=enc@F@dec
    gr=enc@G
    print(name,"hsv",hsv,"spectral radius",max(abs(np.linalg.eigvals(fr))))
    # Small numerical scale makes tanh an accurate linear-state implementation.
    scale=1e-4
    H=44
    wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
    bi=np.zeros((3,H)); bh=np.zeros((3,H))
    V=np.zeros((8,H)); bias=np.r_[S["A_c"],S["B_c"]]
    bi[0,:15]=40; bi[1,:15]=-40
    wi[2,:15]=scale*gr[:,:8]
    wh[2,:15,:15]=fr
    bi[2,:15]=scale*gr[:,8]
    off=15; soff=0
    for p,yo in [("A",0),("B",4)]:
        sm=D[p+"_small"]; bg=D[p+"_big"]; nb=len(bg); ns=len(sm)
        swi=S[p+"_W_ih"].reshape(3,64,8); swh=S[p+"_W_hh"].reshape(3,64,64)
        sbi=S[p+"_b_ih"].reshape(3,64); sbh=S[p+"_b_hh"].reshape(3,64)
        decp=dec[soff:soff+ns]/scale
        wi[:,off:off+nb]=swi[:,bg]
        bi[:,off:off+nb]=sbi[:,bg]; bh[:,off:off+nb]=sbh[:,bg]
        for gate in range(3):
            wh[gate,off:off+nb,:15]=swh[gate][np.ix_(bg,sm)]@decp
            wh[gate,off:off+nb,off:off+nb]=swh[gate][np.ix_(bg,bg)]
        V[yo:yo+4,:15]=S[p+"_V"][:,sm]@decp
        V[yo:yo+4,off:off+nb]=S[p+"_V"][:,bg]
        off+=nb; soff+=ns
    np.savez("/work/"+name+".npz",W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
             b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=bias)
    saved.update({name+"_enc":enc,name+"_dec":dec,name+"_fr":fr,name+"_gr":gr})
np.savez("/work/reductions.npz",**saved)

rng=np.random.default_rng(761104)
N,T=32,256
x=np.zeros((N,T,8))
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49))
            x[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        x[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.integers(32,65)/64*rng.choice([-1,1])
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            x[i,t:min(t+length,T),6]=a; x[i,t:min(t+length,T),7]=b
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",x)
np.save("/work/validation4.npy",x[:4])
