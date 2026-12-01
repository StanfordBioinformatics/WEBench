# WHY: Construct an analytic merge from the shared reachable subspace of the weights;
# no behavioral data or fitting is used. Also generate inputs solely for EXECUTE validation.
import numpy as np
w=np.load("/work/sources.npz")
s=np.load("/work/structure.npz")
rr=np.load("/work/reachable.npz")
H=56
U=rr["joint_U"][:,:16]
L=rr["joint_L"]; G=rr["joint_G"]
scale=1e-4
ih=np.zeros((3,H,8)); hh=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H)); V=np.zeros((8,H))
ih[2,:16]=scale*(U.T@G[:,:8])
hh[2,:16,:16]=U.T@L@U
bi[2,:16]=scale*(U.T@G[:,8])
bi[0,:16]=40.0
bi[1,:16]=-40.0
for j,name in enumerate(["A","B"]):
    non=s[name+"_non"]; lin=s[name+"_lin"]
    dest=np.arange(16+16*j,32+16*j)
    Us=U[j*48:(j+1)*48]
    sih=w[name+"_W_ih"].reshape(3,64,8)
    shh=w[name+"_W_hh"].reshape(3,64,64)
    sbi=w[name+"_b_ih"].reshape(3,64)
    sbh=w[name+"_b_hh"].reshape(3,64)
    for gate in range(3):
        ih[gate,dest]=sih[gate,non]
        hh[gate][np.ix_(dest,dest)]=shh[gate][np.ix_(non,non)]
        hh[gate][np.ix_(dest,np.arange(16))]=shh[gate][np.ix_(non,lin)]@Us/scale
        bi[gate,dest]=sbi[gate,non]
        bh[gate,dest]=sbh[gate,non]
    V[j*4:(j+1)*4,:16]=w[name+"_V"][:,lin]@Us/scale
    V[np.ix_(np.arange(j*4,(j+1)*4),dest)]=w[name+"_V"][:,non]
ans=dict(W_ih=ih.reshape(3*H,8),W_hh=hh.reshape(3*H,H),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=np.r_[w["A_c"],w["B_c"]])
np.savez("/work/answer.npz",**ans)
np.savez("/work/merge_design.npz",U=U,scale=scale,Lr=U.T@L@U,Gr=U.T@G)
print("saved analytic merge; max weight",max(np.max(abs(a)) for a in ans.values()))
rng=np.random.default_rng(20260919)
n=128; T=256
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
            a=int(rng.integers(32,65))/64*(1 if rng.random()<.5 else -1)
            b=rng.choice([a,-a,0.],p=[.5,.25,.25])
            x[i,t:min(T,t+length),6]=a
            x[i,t:min(T,t+length),7]=b
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",x)
for i in range(16):
    np.save(f"/work/inputs8_{i:02d}.npy",x[8*i:8*(i+1)])
for i in range(8):
    np.save(f"/work/inputs16_{i:02d}.npy",x[16*i:16*(i+1)])
np.save("/work/inputs4.npy",x[:4])
print("Saved 128 independently generated validation sequences.")
