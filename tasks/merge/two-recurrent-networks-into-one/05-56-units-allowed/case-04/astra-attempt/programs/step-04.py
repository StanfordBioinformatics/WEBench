# WHY: Construct a merged GRU by weight-only projection onto the shared reachable subspace.
import numpy as np
import scipy.linalg as la
S=np.load("/work/sources.npz"); P=np.load("/work/linear_parts.npz")
val,vec=la.eigh((P["P"]+P["P"].T)/2)
J=vec[:,-15:]
L=P["L"]; Q=P["Q"]
Lr=J.T@L@J; Qr=J.T@Q
print("Projection residuals: input",la.norm(Q-J@Qr)/la.norm(Q),
      "invariance",la.norm(L@J-J@Lr)/la.norm(L@J))
print("Reduced spectral radius",max(abs(la.eigvals(Lr))))
H=56; dA=len(P["A_D"]); dB=len(P["B_D"]); nr=15
scale=0.01
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
c=np.r_[S["A_c"],S["B_c"]]
lin=np.arange(dA+dB,dA+dB+nr)
offset=0; coffset=0; yoffset=0
for p in ("A","B"):
    D=P[p+"_D"]; C=P[p+"_C"]
    dst=np.arange(offset,offset+len(D))
    srcI=S[p+"_W_ih"].reshape(3,64,8)
    srcR=S[p+"_W_hh"].reshape(3,64,64)
    srcbi=S[p+"_b_ih"].reshape(3,64)
    srcbh=S[p+"_b_hh"].reshape(3,64)
    Jp=J[coffset:coffset+len(C)]
    for g in range(3):
        I[g,dst]=srcI[g,D]
        R[g][np.ix_(dst,dst)]=srcR[g][np.ix_(D,D)]
        R[g][np.ix_(dst,lin)]=srcR[g][np.ix_(D,C)]@Jp/scale
        bi[g,dst]=srcbi[g,D]; bh[g,dst]=srcbh[g,D]
    V[yoffset:yoffset+4,dst]=S[p+"_V"][:,D]
    V[yoffset:yoffset+4,lin]=S[p+"_V"][:,C]@Jp/scale
    offset+=len(D); coffset+=len(C); yoffset+=4
bi[0,lin]=40.0
bi[1,lin]=-40.0
I[2,lin]=scale*Qr[:,:8]
bi[2,lin]=scale*Qr[:,8]
R[2][np.ix_(lin,lin)]=Lr
net=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
np.savez("/work/answer.npz",**net)
np.savez("/work/linear_merge.npz",**net)
np.savez("/work/projection.npz",J=J,Lr=Lr,Qr=Qr,scale=scale)
print("Constructed",dA+dB+nr,"active units; max parameter",max(abs(a).max() for a in net.values()))
# Bounded-input linear response envelope, from matrix products only.
K=Q.copy(); envelope=np.zeros(Q.shape[0])
for k in range(256):
    envelope+=np.sum(np.abs(K),axis=1)
    K=L@K
print("Linear bounded-input envelope, max/RMS",envelope.max(),np.sqrt(np.mean(envelope**2)))

# Generate public-law inputs only. No network is evaluated here.
rng=np.random.default_rng(260319)
N=128; T=256
X=np.zeros((N,T,8))
pulsevals=np.r_[np.arange(-64,-31),np.arange(32,65)]
for i in range(N):
    for ch in range(3):
        t=0
        while t<T:
            n=int(rng.integers(8,49))
            X[i,t:min(T,t+n),ch]=rng.integers(-64,65)/64
            t+=n
    for ch in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
    t=0
    while t<T:
        if rng.random()<1/24:
            n=int(rng.integers(1,4))
            a=rng.choice(pulsevals)/64
            typ=rng.choice(3,p=[.5,.25,.25])
            X[i,t:min(T,t+n),6]=a
            X[i,t:min(T,t+n),7]=a if typ==0 else (-a if typ==1 else 0)
            t+=n
        else:
            t+=1
np.save("/work/inputs.npy",X)
np.save("/work/test5.npy",X[:5])
print("Saved 128 public-law input sequences and a five-sequence test batch.")
