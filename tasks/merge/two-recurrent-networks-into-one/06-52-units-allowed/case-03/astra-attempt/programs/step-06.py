# WHY: Write the algebraically reduced baseline and generate public-law test inputs, without running networks.
import numpy as np
D=np.load("/work/sources.npz"); P=np.load("/work/linear_parts.npz"); S=np.load("/work/shared.npz")
H=52; scale=1e-3
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
latent=np.arange(28,44)
wi[2,latent]=scale*S["N"]
wh[2][np.ix_(latent,latent)]=S["M"]
bi[2,latent]=scale*S["e"]
bi[0,latent]=50.; bi[1,latent]=-50.
for j,p in enumerate(["A","B"]):
    old=P[p+"_nl"]; small=P[p+"_lin"]; new=np.arange(14*j,14*(j+1))
    R=S["R"][50*j:50*(j+1)]/scale
    owi=D[p+"_W_ih"].reshape(3,64,8); owh=D[p+"_W_hh"].reshape(3,64,64)
    obi=D[p+"_b_ih"].reshape(3,64); obh=D[p+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,new]=owi[g,old]; bi[g,new]=obi[g,old]; bh[g,new]=obh[g,old]
        wh[g][np.ix_(new,new)]=owh[g][np.ix_(old,old)]
        wh[g][np.ix_(new,latent)]=owh[g][np.ix_(old,small)]@R
    V[4*j:4*j+4,new]=D[p+"_V"][:,old]
    V[4*j:4*j+4,latent]=D[p+"_V"][:,small]@R
result=dict(W_ih=wi.reshape(3*H,8),W_hh=wh.reshape(3*H,H),
            b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/baseline.npz",**result)
np.savez("/work/answer.npz",**result)
rng=np.random.default_rng(819237)
n=160; T=256
X=np.zeros((n,T,8),dtype=np.float64)
for i in range(n):
    for ch in range(3):
        t=0
        while t<T:
            length=int(rng.integers(8,49)); value=int(rng.integers(-64,65))
            X[i,t:min(T,t+length),ch]=value/64; t+=length
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(T,t+length),6]=a; X[i,t:min(T,t+length),7]=b
            t+=length
        else:
            t+=1
np.save("/work/inputs.npy",X)
for start in range(0,n,4):
    np.save(f"/work/input_{start:03d}.npy",X[start:start+4])
print("baseline max weight",max(np.max(np.abs(a)) for a in result.values()))
print("Generated",X.shape,"test inputs.")
