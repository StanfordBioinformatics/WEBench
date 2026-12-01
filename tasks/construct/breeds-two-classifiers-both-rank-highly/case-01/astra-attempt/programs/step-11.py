# WHY: Audit tensor format and whole-domain magnitude bounds, and prepare non-photographic numerical checks without running a network.
import numpy as np, hashlib, json
p="/work/answer.npz"
D=dict(np.load(p))
shapes={
"c1_w":(16,3,3,3),"c1_b":(16,),
"c2_w":(32,16,3,3),"c2_b":(32,),
"c3_w":(48,32,3,3),"c3_b":(48,),
"c4_w":(16,48,1,1),"c4_b":(16,),
"f1_w":(48,1024),"f1_b":(48,),
"f2_w":(8,48),"f2_b":(8,)}
assert set(D)==set(shapes)
for k in D:
    assert D[k].shape==shapes[k] and D[k].dtype==np.float64
    assert np.all(np.isfinite(D[k]))
lo=np.full(3,-100.);hi=np.full(3,100.)
bounds={}
for name in ["c1","c2","c3","c4","f1","f2"]:
    w=D[name+"_w"].astype(np.float32).astype(np.float64)
    b=D[name+"_b"].astype(np.float32).astype(np.float64)
    if name.startswith("c"):
        # Padding can insert zero at any spatial boundary.
        lo=np.minimum(lo,0);hi=np.maximum(hi,0)
        P=np.maximum(w,0).sum(axis=(2,3))
        Q=np.minimum(w,0).sum(axis=(2,3))
        n=int(np.prod(w.shape[1:]))+1
    else:
        if name=="f1":
            lo=np.repeat(lo,64);hi=np.repeat(hi,64)
        P=np.maximum(w,0);Q=np.minimum(w,0)
        n=w.shape[1]+1
    low=P@lo+Q@hi+b
    high=P@hi+Q@lo+b
    gamma=(n*np.finfo(np.float32).eps)/(1-n*np.finfo(np.float32).eps)
    err=gamma*((P-Q)@np.maximum(np.abs(lo),np.abs(hi))+np.abs(b))
    low-=err;high+=err
    if name!="f2":
        low=np.maximum(low,0);high=np.maximum(high,0)
    lo,hi=low,high
    bound=float(max(np.abs(lo).max(),np.abs(hi).max()))
    bounds[name]=bound
    assert bound<np.finfo(np.float32).max/100
print("Conservative absolute bounds:",bounds)
digest=hashlib.sha256(open(p,"rb").read()).hexdigest()
print("Fixed candidate SHA256:",digest)
json.dump({"sha256":digest,"bounds":bounds},open("/work/final_audit.json","w"),indent=2)

y,x=np.mgrid[0:64,0:64]
t=np.empty((4,3,64,64),dtype=np.float64)
t[0]=0
t[1,0]=1.5*np.sin(2*np.pi*x/64)
t[1,1]=1.5*np.cos(2*np.pi*y/64)
t[1,2]=np.sin(2*np.pi*(x+y)/64)
r=np.sqrt((x-31.5)**2+(y-31.5)**2)
t[2,0]=1.5*np.cos(r/5)
t[2,1]=np.sin(r/7)
t[2,2]=1.2*np.cos(r/9)
t[3]=100*(2*((x+y)%2)-1)[None,:,:]
np.save("/work/numerical_checks.npy",t.reshape(4,-1))
print("Prepared four synthetic numerical checks; no inference was performed.")
