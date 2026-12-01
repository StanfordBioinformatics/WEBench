# WHY: Construct the stated weight-only shared-subspace design and generate independent validation inputs without running networks.
import numpy as np
from scipy.linalg import svd
W=np.load("/work/sources.npz")
a=np.load("/work/linear_analysis.npz")
q=np.load("/work/reachability.npz")
L=q["L"]; D=q["D"]
K=[]; M=D.copy()
for k in range(128):
    K.append(M.copy())
    M=L@M
U,ss,_=svd(np.concatenate(K,axis=1),full_matrices=False)
U=U[:,:16]
Ar=U.T@L@U
Dr=U.T@D
print("subspace invariance residual",np.linalg.norm(L@U-U@Ar))
print("drive residual",np.linalg.norm(D-U@Dr))
print("discarded Krylov norm",np.linalg.norm(ss[16:]))
H=52; scale=1e-3
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.concatenate([W["A_c"],W["B_c"]])
bi[0,:16]=40
bi[1,:16]=-40
wi[2,:16]=scale*Dr[:,:8]
bi[2,:16]=scale*Dr[:,8]
wh[2,:16,:16]=Ar
for j,s in enumerate(["A","B"]):
    lin=a[s+"_lin"]; non=a[s+"_non"]
    dest=np.arange(16+16*j,32+16*j)
    E=U[48*j:48*(j+1)]/scale
    swi=W[s+"_W_ih"].reshape(3,64,8)
    swh=W[s+"_W_hh"].reshape(3,64,64)
    sbi=W[s+"_b_ih"].reshape(3,64)
    sbh=W[s+"_b_hh"].reshape(3,64)
    for g in range(3):
        wi[g,dest]=swi[g,non]
        bi[g,dest]=sbi[g,non]
        bh[g,dest]=sbh[g,non]
        wh[g][np.ix_(dest,np.arange(16))]=swh[g][np.ix_(non,lin)]@E
        wh[g][np.ix_(dest,dest)]=swh[g][np.ix_(non,non)]
    V[4*j:4*j+4,:16]=W[s+"_V"][:,lin]@E
    V[np.ix_(np.arange(4*j,4*j+4),dest)]=W[s+"_V"][:,non]
net=dict(W_ih=wi.reshape(3*H,8),W_hh=wh.reshape(3*H,H),
         b_ih=bi.reshape(3*H),b_hh=bh.reshape(3*H),V=V,c=c)
np.savez("/work/answer.npz",**net)
np.savez("/work/design.npz",U=U,Ar=Ar,Dr=Dr,scale=scale)
print("parameter maximum",max(np.max(np.abs(v)) for v in net.values()))
rng=np.random.default_rng(108291)
X=np.zeros((100,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            value=int(rng.integers(-64,65))/64
            X[i,t:min(t+length,256),ch]=value
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            rel=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=amp
            X[i,t:min(t+length,256),7]=rel*amp
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for j in range(20):
    np.save(f"/work/test_{j:02d}.npy",X[5*j:5*j+5])
print("Saved candidate and 20 validation batches of five sequences.")
