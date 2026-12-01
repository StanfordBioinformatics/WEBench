# WHY: Algebraically merge the heads, preserving their real-arithmetic logits
# for every nonnegative pooled feature vector; no behavioral fitting.
import numpy as np

Fnew=np.zeros((64,128),dtype=np.float64)
bnew=np.zeros(64,dtype=np.float64)
Onew=np.zeros((18,64),dtype=np.float64)
dnew=np.zeros(18,dtype=np.float64)
cursor=0
records=[]

for head,offset in (("A",0),("B",9)):
    F=np.array(W[head+"_fc1_w"],dtype=np.float64)
    b=np.array(W[head+"_fc1_b"],dtype=np.float64)
    O=np.array(W[head+"_fc2_w"],dtype=np.float64)
    d=np.array(W[head+"_fc2_b"],dtype=np.float64)

    linear=np.all(F>=0,axis=1)&(b>=0)
    nonlinear=np.flatnonzero(~linear)
    n=len(nonlinear)
    assert cursor+n+10<=64
    Fnew[cursor:cursor+n]=F[nonlinear]
    bnew[cursor:cursor+n]=b[nonlinear]
    Onew[offset:offset+9,cursor:cursor+n]=O[:,nonlinear]
    cursor+=n

    M=O[:,linear]@F[linear]
    c=d+O[:,linear]@b[linear]
    envelope=np.maximum(0.0,-np.min(M,axis=0))
    P=M+envelope[None,:]
    assert np.all(P>=0) and np.all(envelope>=0)
    Fnew[cursor:cursor+9]=P
    Fnew[cursor+9]=envelope
    Onew[offset:offset+9,cursor:cursor+9]=np.eye(9)
    Onew[offset:offset+9,cursor+9]=-1.0
    dnew[offset:offset+9]=c

    recovered=Onew[offset:offset+9,cursor:cursor+10]@Fnew[cursor:cursor+10]
    recovered32=(Onew[offset:offset+9,cursor:cursor+10].astype(np.float32).astype(np.float64)
                 @ Fnew[cursor:cursor+10].astype(np.float32).astype(np.float64))
    print(head, "affine units",int(linear.sum()),"retained ReLUs",n,
          "nonlinear indices",nonlinear.tolist())
    print("Affine coefficient reconstruction max error:",
          float(np.max(np.abs(recovered-M))))
    print("Coefficient error after float32 weight storage:",
          float(np.max(np.abs(recovered32-M))))
    print("Folded-bias float32 storage error:",
          float(np.max(np.abs(c.astype(np.float32).astype(np.float64)-c))))
    records.append((head,int(linear.sum()),n))
    cursor+=10

assert cursor<=64
arrays=dict(fc1_w=Fnew,fc1_b=bnew,fc2_w=Onew,fc2_b=dnew)
for k,v in arrays.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    print(k,v.shape,"max magnitude",float(np.max(np.abs(v))))
np.savez("/work/answer.npz",**arrays)
print("Units used:",cursor,"; zero-padded:",64-cursor)

# Synthetic inputs are saved only for a subsequent permitted EXECUTE check.
rng=np.random.default_rng(721)
images=np.zeros((5,3,64,64),dtype=np.float64)
images[1]=-2.0
images[2]=rng.uniform(-2.0,2.0,size=(3,64,64))
t=np.linspace(-2.0,2.0,64)
images[3,0]=t[None,:]
images[3,1]=t[:,None]
images[3,2]=(t[None,:]+t[:,None])/2
r,c=np.indices((64,64))
images[4]=np.stack([np.where(((r//s+c//s)%2)==0,-1.5,1.5)
                    for s in (4,8,16)])
np.save("/work/algebra_check_images.npy",images)
