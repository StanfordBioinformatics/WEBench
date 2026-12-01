# WHY: Analyze weight bit patterns under the stated Adam step bound using float32-addition lattice geometry only.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
t=np.arange(8)
a=.1*.9**t/(1-.9**8)
b=.001*.999**t/(1-.999**8)
bound=.001*np.sqrt(np.sum(a*a/b))
print("Absolute Adam step-8 bound",bound)
def ulp(v):
    _,e=np.frexp(np.abs(v))
    return np.exp2(e-24)
def likelihood(V,lo,hi,ngrid=8192):
    w=V.ravel()
    ix=np.flatnonzero((np.abs(w)<.008)&(w!=0))
    y=w[ix]
    bits=np.abs(y).astype(np.float32).view(np.uint32)
    even=(bits&1)==0
    uy=ulp(y)
    mag=lo+(np.arange(ngrid)+.5)*(hi-lo)/ngrid
    ud=ulp(mag)
    ans=[]
    for sgn in [1,-1]:
        out=np.empty(len(y))
        for start in range(0,len(y),64):
            yy=y[start:start+64,None]
            uu=uy[start:start+64,None]
            q=np.minimum(ulp(yy-sgn*mag[None,:]),ud[None,:])
            ratio=q/uu
            k=np.rint(np.log2(ratio)).astype(int)
            mask=np.left_shift(np.uint64(1),np.maximum(k,0).astype(np.uint64))-1
            divisible=(bits[start:start+64,None].astype(np.uint64)&mask)==0
            val=np.where(ratio<1,
                         1+np.where(even[start:start+64,None],1,-1)*ratio,
                         np.where(divisible,ratio,0))
            out[start:start+64]=val.mean(axis=1)
        full=np.ones(w.shape); full[ix]=out
        ans.append(full.reshape(V.shape))
    return ans
for lo,hi in [(0,bound),(.0003,bound),(.0005,bound),(.0007,bound)]:
    pp,pm=likelihood(B,lo,hi)
    llr=np.log((pp+1e-8)/(pm+1e-8))
    r=llr.sum(axis=1)
    print("magnitude interval",lo,hi,"fc1 total log-likelihood ratios",r.sum(),"std",r.std())
    print("fc1-row evidence correlations with fc2",np.array([np.corrcoef(A[j],r)[0,1] for j in range(12)]))
    ap,am=likelihood(A,lo,hi)
    print("fc2 row signed log-evidence",np.log((ap+1e-8)/(am+1e-8)).sum(axis=1))
    np.savez(f"/work/rounding_{lo:.4f}.npz",pp=pp,pm=pm,llr=llr,ap=ap,am=am)
for name,V in [("fc1",B),("fc2",A)]:
    print(name,"small-weight parity")
    for lo,hi in [(0,.00025),(.00025,.0005),(.0005,.001),(.001,.002),(.002,.004),(.004,.008)]:
        mask=(np.abs(V)>=lo)&(np.abs(V)<hi)
        vals=V[mask].astype(np.float32)
        print(lo,hi,len(vals),"even",np.mean((vals.view(np.uint32)&1)==0))
