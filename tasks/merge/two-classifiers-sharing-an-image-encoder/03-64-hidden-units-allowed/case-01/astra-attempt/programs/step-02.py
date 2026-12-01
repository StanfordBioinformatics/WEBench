# WHY: Construct an algebraically exact merged head from weights only, without fitting.
import numpy as np

fw=np.zeros((64,128),dtype=np.float64)
fb=np.zeros(64,dtype=np.float64)
vw=np.zeros((15,64),dtype=np.float64)
vb=np.zeros(15,dtype=np.float64)
linear_maps=[]
cursor=0

for name,offset,k in [("A",0,9),("B",9,6)]:
    U=np.asarray(W[name+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[name+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[name+"_fc2_w"],dtype=np.float64)
    c=np.asarray(W[name+"_fc2_b"],dtype=np.float64)
    linear=(U.min(axis=1)>=0)&(b>=0)
    keep=np.flatnonzero(~linear)
    n=len(keep)
    fw[cursor:cursor+n]=U[keep]
    fb[cursor:cursor+n]=b[keep]
    vw[offset:offset+k,cursor:cursor+n]=V[:,keep]
    cursor+=n
    L=V[:,linear]@U[linear]
    vb[offset:offset+k]=c+V[:,linear]@b[linear]
    linear_maps.append((offset,L))
    print(name, "linear units folded:",int(linear.sum()),
          "nonlinear units preserved:",n,
          "max folded coefficient:",float(np.abs(L).max()))

assert cursor==33
for offset,L in linear_maps:
    for j,row in enumerate(L):
        fw[cursor]=row
        fw[cursor+1]=-row
        vw[offset+j,cursor]=1.
        vw[offset+j,cursor+1]=-1.
        cursor+=2
assert cursor==63

arrays=dict(fc1_w=fw,fc1_b=fb,fc2_w=vw,fc2_b=vb)
for name,a in arrays.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.abs(a).max()<=1e6
    print(name,a.shape,"maximum magnitude:",float(np.abs(a).max()))
np.savez("/work/answer.npz",**arrays)

# Fixed synthetic inputs solely for an EXECUTE numerical sanity check.
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2.
images[2]=2.
yy,xx=np.indices((64,64))
images[3]=np.broadcast_to(2.*((xx//8+yy//8)%2)*2.-2.,(3,64,64))
images[4]=np.random.default_rng(154).uniform(-2.,2.,(3,64,64))
np.save("/work/sanity_images.npy",images)
print("Saved /work/answer.npz; 63 active slots and one zero slot.")
