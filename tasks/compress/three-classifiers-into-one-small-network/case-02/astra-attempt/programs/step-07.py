# WHY: Construct the final CNN by tensor contraction and positive factorization, without network execution.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from compress_lib import compress,resize_kernel,dc
D=np.load("/work/source_weights.npz")
U=np.load("/work/balancing.npz")
I=np.load("/work/importance.npz")
C=np.load("/work/early_compression.npz")

def fraction_two(n,a,b):
    # Fraction of spatial indices at which all three path positions exist.
    return max(0,n-(max(0,a,a+b)-min(0,a,a+b)))/n

def collapse(j,A):
    r=np.zeros((96,96,3,3))
    w4=D[f"m{j}_conv4_w"]
    for g in range(4):
        r[24*g:24*(g+1),24*g:24*(g+1)]=w4[24*g:24*(g+1)]
    r[np.arange(96),np.arange(96),1,1]+=1
    r=np.einsum("oihw,ik->okhw",r,A,optimize=True)
    w5=D[f"m{j}_conv5_w"]
    w6=D[f"m{j}_conv6_w"]
    t=np.zeros((128,A.shape[1],3,9))
    for h in range(3):
        for v in range(3):
            for k in range(7):
                off=k-3+v-1
                frac=fraction_two(8,k-3,v-1)/(1-abs(off)/8)
                t[:,:,h,v+k]+=frac*(w5[:,:,0,k]@r[:,:,h,v])
    z=np.zeros((128,A.shape[1],9,9))
    for h in range(3):
        for k in range(7):
            off=k-3+h-1
            frac=fraction_two(8,k-3,h-1)/(1-abs(off)/8)
            z[:,:,h+k,:]+=frac*np.einsum("oi,icw->ocw",w6[:,:,k,0],t[:,:,h,:],optimize=True)
    z=np.einsum("oi,ichw->ochw",D[f"m{j}_fc1_w"],z,optimize=True)
    z *= .8*.5*.5
    z=resize_kernel(z,(3,3),8)
    # A fixed normalization prior for the last folded-BN channel offsets.
    u6=np.full(128,.4)
    center=D[f"m{j}_fc1_w"]@u6+D[f"m{j}_fc1_b"]
    b=center-dc(z,8).sum(axis=1)
    return z,b,center

rows=[];biases=[];centers=[];scales=[];importance=[];heads=[]
for j in range(3):
    w,b,t=collapse(j,C[f"map3_{j}"])
    scale=np.sqrt(np.sum(w*w,axis=(1,2,3))+.1*b*b)
    scale=np.maximum(scale,.05*np.median(scale))
    rows.append(w);biases.append(b);centers.append(t);scales.append(scale)
    importance.append(I[f"m{j}_shead"])
    f=D[f"m{j}_fc2_w"]
    heads.append((f-f.mean(axis=0,keepdims=True))/3)
    print("folded member",j,"kernel norm",round(float(np.linalg.norm(w)),4),
          "bias norm",round(float(np.linalg.norm(b)),4))
w,b,A=compress(np.concatenate(rows),np.concatenate(biases),
               np.concatenate(scales),np.concatenate(importance),64,.5,2077,head=True)
out={k:C[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
out["c4_w"]=w
out["c4_b"]=b
O=np.concatenate(heads,axis=1)
out["fc_w"]=O@A
bb=np.mean([D[f"m{j}_fc2_b"] for j in range(3)],axis=0)
bb-=bb.mean()
student_center=b+dc(w,8).sum(axis=1)
center_residual=np.concatenate(centers)-A@student_center
out["fc_b"]=bb+.5*O@center_residual
out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
assert sum(a.size for a in out.values())==48090
assert all(np.isfinite(a).all() for a in out.values())
np.savez("/work/answer.npz",**out)
np.savez("/work/head_compression.npz",mapping=A,center_residual=center_residual,
         folded_w=np.concatenate(rows),folded_b=np.concatenate(biases))
for k,v in out.items():
    print(k,v.shape,"norm",round(float(np.linalg.norm(v)),5),
          "maxabs",round(float(np.max(np.abs(v))),5))
print("Parameter count:",sum(v.size for v in out.values()))
