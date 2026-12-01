# WHY: Search only weight quantization for an unknown rollback scale; no network outputs, activations, or examples are used.
import numpy as np
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
rng=np.random.default_rng(19)
for j in [0,1,4,5,6]:
    D=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    if j==1: D[3,-1]-=.525
    if j==5: D[[1,3,6],-1]+=1.2
    rows=[0,1,2,5,6,7,10,11] if j==4 else list(range(12))
    b=B[rows,:128].ravel()
    d=D[rows,:128].ravel()
    eligible=np.where((np.abs(b)>.125)&(np.abs(d)>.0008)&(np.abs(d)<.003))[0]
    if not len(eligible):
        eligible=np.where((np.abs(b)>.0625)&(np.abs(d)>.0005)&(np.abs(d)<.005))[0]
    idx=eligible[np.argmin(np.abs(d[eligible])/np.abs(b[eligible]))]
    # Search inverse strengths m in [.1, 6]; one source entry gives an exhaustive float32 lattice.
    lo,hi=sorted([b[idx]+.1*d[idx],b[idx]+6*d[idx]])
    # The selected entry stays one sign, so positive magnitudes enumerate monotonically.
    sign=1 if lo>0 else -1
    if lo<=0<=hi:
        print(j,"reference entry crosses zero; skipped")
        continue
    fmin=np.float32(min(abs(lo),abs(hi))); fmax=np.float32(max(abs(lo),abs(hi)))
    imin=max(0,int(fmin.view(np.uint32))-2)
    imax=int(fmax.view(np.uint32))+2
    checkidx=np.argsort(np.abs(d))[::-1][:20]
    found=[]
    for start in range(imin,imax+1,200000):
        vals=sign*np.arange(start,min(imax+1,start+200000),dtype=np.uint32).view(np.float32).astype(float)
        m=(vals-b[idx])/d[idx]
        m=m[(m>=.1)&(m<=6)]
        for q in checkidx:
            v=b[q]+m*d[q]
            m=m[np.abs(v-v.astype(np.float32))<1e-10]
            if not len(m): break
        for s in m:
            # Refine the multiplier against its proposed float32 weight target.
            for _ in range(3):
                t=(b+s*d).astype(np.float32).astype(float)
                s=np.dot(d,t-b)/np.dot(d,d)
            t=b+s*d
            err=np.max(np.abs(t-t.astype(np.float32)))
            if err<1e-10:
                found.append((float(s),float(err)))
    print("candidate",j,"reference",idx,"lattice size",imax-imin+1,
          "inverse-strength matches",found[:30],"total",len(found))
