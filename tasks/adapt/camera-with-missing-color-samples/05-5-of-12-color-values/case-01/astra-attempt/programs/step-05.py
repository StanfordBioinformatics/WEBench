# WHY: Write the analytic covariance-weighted camera inverse into conv1 and bn1.
# Also prepare an algebraic unit test, not training data or a performance estimate.
import numpy as np
D=np.load("/work/source_arrays.npz")
S=np.load("/work/patch_statistics.npz")
A=D["conv1_w"].reshape(96,12)
C,mu,M,live=S["C"],S["mu"],S["M"],S["live"]
N=M[live]
L=np.linalg.solve(N@C@N.T,N@C).T
Lf=np.zeros((12,12))
Lf[:,live]=L
P=Lf@M
d=2*(M@np.ones(12)-np.ones(12))
Anew=A@Lf
mean_new=D["bn1_mean"]-A@mu+Anew@(M@mu+d)
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in D.files if k!="cam_resp"}
out["conv1_w"]=Anew.reshape(96,3,2,2)
out["bn1_mean"]=mean_new
np.savez("/work/answer.npz",**out)
print("arrays saved:",len(out))
print("changed arrays:",[k for k in out if not np.array_equal(out[k],D[k])])
print("max absolute new conv1 weight:",np.max(np.abs(Anew)))
print("coefficient identity error:",np.max(np.abs(Anew@M-A@P)))
print("offset identity error:",np.max(np.abs(
    (mean_new-D["bn1_mean"])-(Anew@d-A@(np.eye(12)-P)@mu))))
print("all arrays finite and bounded:",
      all(np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in out.values()))

# Generate four bounded images in mu + range(L), on which reconstruction is exact.
# Only image construction and the specified camera transformation are performed.
yy,xx=np.mgrid[0:32,0:32]
images=[]
rng=np.random.default_rng(42167)
E,U=np.linalg.eigh(N@C@N.T)
root=(U*np.sqrt(E))@U.T
for j in range(4):
    fields=np.empty((5,32,32))
    for q in range(5):
        fx,fy=rng.integers(1,5,size=2)
        phase=rng.uniform(-np.pi,np.pi)
        fields[q]=np.sin(2*np.pi*(fx*xx+fy*yy)/32+phase)
    delta=(L@root@fields.reshape(5,-1)).reshape(12,32,32)
    scale=1.1/np.max(np.abs(delta))
    patches=mu[:,None,None]+scale*delta
    image=patches.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    images.append(image)
original=np.array(images)
rgb=(original+2)/4
camera=np.empty_like(rgb)
R=D["cam_resp"]
for a in range(2):
    for b in range(2):
        camera[:,:,a::2,b::2]=np.einsum("kc,nchw->nkhw",R[a,b],rgb[:,:,a::2,b::2])
test=np.concatenate([original,4*camera-2],axis=0).astype(np.float32)
np.save("/work/algebraic_test_inputs.npy",test)
print("original RGB range:",rgb.min(),rgb.max())
print("test input shape/range:",test.shape,test.min(),test.max())
