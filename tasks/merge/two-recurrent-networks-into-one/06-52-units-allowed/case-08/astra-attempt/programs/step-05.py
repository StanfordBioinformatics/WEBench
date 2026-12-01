# WHY: Construct a 52-unit GRU analytically from the joint reachable subspace, and generate test inputs without running networks.
import numpy as np
d=np.load("/work/sources.npz")
lp=np.load("/work/linear_parts.npz")
j=np.load("/work/joint_linear.npz")
H=52; q=15; scale=1e-4
Q=j["U"][:,:q]
out=dict(W_ih=np.zeros((3*H,8)), W_hh=np.zeros((3*H,H)),
         b_ih=np.zeros(3*H), b_hh=np.zeros(3*H),
         V=np.zeros((8,H)), c=np.concatenate((d["A_c"],d["B_c"])))
wi=out["W_ih"].reshape(3,H,8); wh=out["W_hh"].reshape(3,H,H)
bi=out["b_ih"].reshape(3,H); bh=out["b_hh"].reshape(3,H)
bi[0,:q]=40.0; bi[1,:q]=-40.0
wi[2,:q]=scale*Q.T@j["G"]
wh[2,:q,:q]=Q.T@j["F"]@Q
bi[2,:q]=scale*Q.T@j["b"]
cursor=q; row=0
for p,ys in (("A",slice(0,4)),("B",slice(4,8))):
    lin=lp[p+"_lin"]; non=lp[p+"_non"]; n=len(non); sl=slice(cursor,cursor+n)
    L=Q[row:row+len(lin)]/scale
    swi=d[p+"_W_ih"].reshape(3,64,8); swh=d[p+"_W_hh"].reshape(3,64,64)
    wi[:,sl]=swi[:,non]
    bi[:,sl]=d[p+"_b_ih"].reshape(3,64)[:,non]
    bh[:,sl]=d[p+"_b_hh"].reshape(3,64)[:,non]
    for g in range(3):
        wh[g,sl,:q]=swh[g][np.ix_(non,lin)]@L
        wh[g,sl,sl]=swh[g][np.ix_(non,non)]
    out["V"][ys,:q]=d[p+"_V"][:,lin]@L
    out["V"][ys,sl]=d[p+"_V"][:,non]
    cursor+=n; row+=len(lin)
np.savez("/work/answer.npz",**out)
np.savez("/work/linear_merge.npz",**out)
print("Active units",cursor,"padded units",H-cursor)
print("Maximum parameter magnitude",max(np.max(np.abs(a)) for a in out.values()))
print("Reachable-map residual",np.linalg.norm(j["F"]@Q-Q@(Q.T@j["F"]@Q)))
rng=np.random.default_rng(278391)
def inputs(n,T=256):
    x=np.zeros((n,T,8))
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                val=rng.integers(-64,65)/64
                x[i,t:min(t+length,T),ch]=val
                t+=length
        for ch in range(3,6):
            amp=int(rng.integers(16,65))
            x[i,:,ch]=rng.integers(-amp,amp+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                amp=int(rng.integers(32,65))/64*rng.choice([-1,1])
                mode=rng.choice([1,-1,0],p=[.5,.25,.25])
                x[i,t:min(t+length,T),6]=amp
                x[i,t:min(t+length,T),7]=mode*amp
                t+=length
            else: t+=1
    return x
x=inputs(160)
np.save("/work/test_inputs.npy",x)
np.save("/work/test_first5.npy",x[:5])
print("Saved candidate and",len(x),"independent test sequences.")
