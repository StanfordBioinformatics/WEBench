# WHY: Build an algebraically equivalent head on g >= 0; verify weight identities, not network behavior.
import numpy as np

nonlinear_U=[]
nonlinear_b=[]
nonlinear_V=[]
L=np.zeros((18,128),dtype=np.float64)
c=np.zeros(18,dtype=np.float64)
counts={}
for head,offset in [("A",0),("B",9)]:
    U=np.asarray(W[head+"_fc1_w"],dtype=np.float64)
    b=np.asarray(W[head+"_fc1_b"],dtype=np.float64)
    V=np.asarray(W[head+"_fc2_w"],dtype=np.float64)
    active=(U>=0).all(axis=1)&(b>=0)
    idx=np.flatnonzero(~active)
    counts[head]=(int(active.sum()),len(idx))
    L[offset:offset+9]=V[:,active]@U[active]
    c[offset:offset+9]=np.asarray(W[head+"_fc2_b"])+V[:,active]@b[active]
    nonlinear_U.append(U[idx])
    nonlinear_b.append(b[idx])
    cols=np.zeros((18,len(idx)),dtype=np.float64)
    cols[offset:offset+9]=V[:,idx]
    nonlinear_V.append(cols)
    print(head, "always-linear units:",int(active.sum()),
          "retained nonlinear units:",idx.tolist())

U_nl=np.concatenate(nonlinear_U,axis=0)
b_nl=np.concatenate(nonlinear_b)
V_nl=np.concatenate(nonlinear_V,axis=1)
n=len(b_nl)

# For every g >= 0:
# relu((L_r+s)g) - relu(s g) = L_r g.
s=np.maximum(0,-L.min(axis=0))
used=n+18+1
assert used<=64
fc1_w=np.zeros((64,128),dtype=np.float64)
fc1_b=np.zeros(64,dtype=np.float64)
fc2_w=np.zeros((18,64),dtype=np.float64)
fc2_b=c.copy()
fc1_w[:n]=U_nl
fc1_b[:n]=b_nl
fc2_w[:,:n]=V_nl
fc1_w[n:n+18]=L+s
fc1_w[n+18]=s
fc2_w[:,n:n+18]=np.eye(18)
fc2_w[:,n+18]=-1
assert (fc1_w[n:]>=0).all()
assert (fc1_b[n:]>=0).all()

reconstructed_L=fc2_w[:,n:]@fc1_w[n:]
print("Counts (linear, nonlinear):",counts)
print("Used units:",used,"zero padding:",64-used)
print("Affine weight identity max error:",np.max(np.abs(reconstructed_L-L)))
print("Nonlinear tensors preserved:",
      np.array_equal(fc1_w[:n],U_nl) and
      np.array_equal(fc1_b[:n],b_nl) and
      np.array_equal(fc2_w[:,:n],V_nl))
print("Linear map range:",L.min(),L.max())
print("Shared baseline range:",s.min(),s.max())
print("Float32 effective linear-weight rounding error:",
      np.max(np.abs(fc1_w[n:n+18].astype(np.float32).astype(np.float64)
                    -fc1_w[n+18].astype(np.float32).astype(np.float64)-L)))
arrays=dict(fc1_w=fc1_w,fc1_b=fc1_b,fc2_w=fc2_w,fc2_b=fc2_b)
for key,val in arrays.items():
    assert val.dtype==np.float64 and np.isfinite(val).all() and np.max(np.abs(val))<=1e6
    print(key,val.shape,"max magnitude",np.max(np.abs(val)))
np.savez("/work/answer.npz",**arrays)

# Fixed synthetic images for an optional EXECUTE-only implementation check.
images=np.zeros((5,3,64,64),dtype=np.float64)
images[0]=-2
images[1]=0
images[2]=2
yy,xx=np.mgrid[:64,:64]
images[3]=np.broadcast_to(4*((xx//8+yy//8)%2)-2,(3,64,64))
images[4,0]=4*xx/63-2
images[4,1]=4*yy/63-2
images[4,2]=2*np.sin((xx+yy)*np.pi/16)
np.save("/work/synthetic_check.npy",images)
