# WHY: Construct the merged GRU by a weight-only change of coordinates, and generate independent validation inputs without running any network.
import numpy as np
from pathlib import Path
D=np.load("/work/sources.npz")
S=np.load("/work/linear_structure.npz")
J=np.load("/work/joint_structure.npz")
P=J["U"][:,:16]
scale=0.01
H=52
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
# Shared small-amplitude state s = scale * P.T @ [linear_state_A; linear_state_B].
I[2,:16]=scale*(P.T@J["G"])
R[2,:16,:16]=P.T@J["M"]@P
bi[2,:16]=scale*(P.T@J["b"])
bi[0,:16]=60.0
bi[1,:16]=-60.0
for k,p in enumerate(["A","B"]):
    L=S[p+"_L"]; N=S[p+"_N"]
    q=np.arange(16+15*k,31+15*k)
    Ip=D[p+"_W_ih"].reshape(3,64,8)
    Rp=D[p+"_W_hh"].reshape(3,64,64)
    bp=D[p+"_b_ih"].reshape(3,64)
    hp=D[p+"_b_hh"].reshape(3,64)
    lift=P[k*49:(k+1)*49]/scale
    for g in range(3):
        I[g,q]=Ip[g,N]
        bi[g,q]=bp[g,N]; bh[g,q]=hp[g,N]
        R[g][np.ix_(q,q)]=Rp[g][np.ix_(N,N)]
        R[g][np.ix_(q,np.arange(16))]=Rp[g][np.ix_(N,L)]@lift
    V[4*k:4*k+4,:16]=D[p+"_V"][:,L]@lift
    V[4*k:4*k+4,q]=D[p+"_V"][:,N]
ans=dict(W_ih=I.reshape(3*H,8),W_hh=R.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[D["A_c"],D["B_c"]])
np.savez("/work/answer.npz",**ans)
print("Saved answer. Max absolute entry:", max(np.abs(a).max() for a in ans.values()))
# Input generator follows the stated law, with independent segmentations for channels 0,1,2.
code = '''
import numpy as np
def inputs(seed,n=16,T=256):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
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
                a=int(rng.integers(32,65))*rng.choice([-1,1])/64
                v=rng.choice([1,-1,0],p=[0.5,0.25,0.25])
                x[i,t:min(T,t+length),6]=a
                x[i,t:min(T,t+length),7]=v*a
                t+=length
            else:
                t+=1
    return x
'''
Path("/work/input_law.py").write_text(code)
exec(code)
for batch in range(8):
    np.save(f"/work/validation_{batch}.npy",inputs(573101+batch))
print("Generated 8 independent validation batches of 16 sequences.")
