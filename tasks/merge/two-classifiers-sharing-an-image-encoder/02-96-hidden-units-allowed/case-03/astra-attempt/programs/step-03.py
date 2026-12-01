# WHY: Algebraically fold always-active units and preserve all other units;
# no examples, activations, or behavior-based fitting are used.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fw=np.zeros((96,128),dtype=np.float64)
fb=np.zeros(96,dtype=np.float64)
vw=np.zeros((15,96),dtype=np.float64)
vb=np.zeros(15,dtype=np.float64)
cursor=0
records=[]

for name,start,k in (("A",0,7),("B",7,8)):
    u=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    v=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    linear=(u.min(axis=1)>=0)&(b>=0)
    other=np.flatnonzero(~linear)
    n=len(other)

    fw[cursor:cursor+n]=u[other]
    fb[cursor:cursor+n]=b[other]
    vw[start:start+k,cursor:cursor+n]=v[:,other]
    cursor+=n

    L=v[:,linear]@u[linear]
    vb[start:start+k]=c+v[:,linear]@b[linear]
    for row in range(k):
        fw[cursor]=L[row]
        fw[cursor+1]=-L[row]
        vw[start+row,cursor]=1.
        vw[start+row,cursor+1]=-1.
        cursor+=2
    records.append((name,int(linear.sum()),n,float(np.max(np.abs(L)))))

out=dict(fc1_w=fw,fc1_b=fb,fc2_w=vw,fc2_b=vb)
for key,a in out.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**out)
print("Folded heads (name, linear units, retained units, max |L|):",records)
print("Allocated units:",cursor,"; zero padding:",96-cursor)
print("Tensor maxima:",{key:float(np.max(np.abs(a))) for key,a in out.items()})

# Fixed synthetic probes for an EXECUTE-only numerical sanity check.
rng=np.random.default_rng(1742)
images=np.zeros((5,3,64,64),dtype=np.float32)
images[1]=rng.uniform(-2,2,(3,64,64))
yy,xx=np.mgrid[:64,:64]
images[2,0]=(xx/63*4-2).astype(np.float32)
images[2,1]=(yy/63*4-2).astype(np.float32)
images[2,2]=((xx+yy)/126*4-2).astype(np.float32)
images[3]=(((xx//8+yy//8)%2)*4-2).astype(np.float32)[None,:,:]
images[4]=np.array([-1.5,0.5,1.5],dtype=np.float32)[:,None,None]
np.save("/work/probes.npy",images)
