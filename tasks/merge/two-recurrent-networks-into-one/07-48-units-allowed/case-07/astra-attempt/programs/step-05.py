# WHY: Construct the merged GRU by a weight-derived linear coordinate transformation, and generate lawful inputs solely for EXECUTE validation.
import numpy as np
w=np.load("/work/sources.npz"); s=np.load("/work/linear_parts.npz"); a=np.load("/work/shared_linear.npz")
H=48; m=16; scale=0.01; Q=a["U"][:,:m]
net=dict(W_ih=np.zeros((3*H,8)),W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H),b_hh=np.zeros(3*H),V=np.zeros((8,H)),
         c=np.r_[w["A_c"],w["B_c"]])
I=net["W_ih"].reshape(3,H,8); R=net["W_hh"].reshape(3,H,H)
bi=net["b_ih"].reshape(3,H); bh=net["b_hh"].reshape(3,H)
bi[0,:m]=100.; bi[1,:m]=-100.
I[2,:m]=scale*Q.T@a["N"]
R[2,:m,:m]=Q.T@a["M"]@Q
bi[2,:m]=scale*Q.T@a["d"]
loff=0; qoff=m
for j,p in enumerate(("A","B")):
    l=s[p+"_l"]; q=s[p+"_q"]; U=Q[loff:loff+len(l)]
    ni=np.arange(qoff,qoff+len(q))
    srcI=w[p+"_W_ih"].reshape(3,64,8); srcR=w[p+"_W_hh"].reshape(3,64,64)
    I[:,ni]=srcI[:,q]
    bi[:,ni]=w[p+"_b_ih"].reshape(3,64)[:,q]
    bh[:,ni]=w[p+"_b_hh"].reshape(3,64)[:,q]
    for g in range(3):
        R[g][np.ix_(ni,np.arange(m))]=srcR[g][np.ix_(q,l)]@U/scale
        R[g][np.ix_(ni,ni)]=srcR[g][np.ix_(q,q)]
    net["V"][4*j:4*j+4,:m]=w[p+"_V"][:,l]@U/scale
    net["V"][np.ix_(np.arange(4*j,4*j+4),ni)]=w[p+"_V"][:,q]
    loff+=len(l); qoff+=len(q)
np.savez("/work/answer.npz",**net)
np.savez("/work/linear_merge.npz",**net)
print("Active units:",qoff,"maximum weight:",max(np.max(np.abs(v)) for v in net.values()))

rng=np.random.default_rng(606121)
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
            amp=int(rng.integers(32,65))/64 * rng.choice([-1,1])
            relation=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(t+length,256),6]=amp
            X[i,t:min(t+length,256),7]=relation*amp
            t+=length
        else:
            t+=1
np.save("/work/validation.npy",X)
for k in range(16):
    np.save(f"/work/validation_{k:02d}.npy",X[4*k:4*k+4])
print("Saved 64 independent validation sequences in batches of four.")
