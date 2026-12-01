# WHY: Create bounded synthetic inputs for an EXECUTE-only folding check.
# These use camera equations and covariance-derived directions, not network activations.
import numpy as np
Z=np.load("/work/source_arrays.npz")
D=np.load("/work/reconstruction.npz")
S,R,K,mu=D["Sigma"],D["R"],D["K"],D["mu"]
U=np.linalg.qr(S@R.T)[0]
print("Measurement-consistency error:",np.max(np.abs(R@K-np.eye(5))))
print("Preserved-subspace error:",np.max(np.abs(K@R@U-U)))
i,j=np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
original=[]
camera=[]
for n in range(4):
    fields=np.array([
        np.sin((k+1)*np.pi*(i+.5)/32+n*.3)
        * np.cos((1+(k+n)%3)*np.pi*(j+.5)/32-k*.2)
        for k in range(5)])
    delta=np.einsum("dc,cij->dij",U,fields)
    delta*=0 if n==0 else 1.2/np.max(np.abs(delta))
    patches=(mu[:,None,None]+delta).reshape(3,4,32,32)
    x=np.empty((3,64,64))
    for a in range(2):
        for b in range(2):
            x[:,a::2,b::2]=patches[:,2*a+b]
    p=(x+2)/4
    y=np.empty_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2]=np.einsum("kc,cij->kij",Z["cam_resp"][a,b],p[:,a::2,b::2])
    original.append(x)
    camera.append(4*y-2)
inputs=np.array(original+camera,dtype=np.float64)
np.save("/work/folding_inputs.npy",inputs)
print("Synthetic photograph pixel range:",(np.min((np.array(original)+2)/4),
                                             np.max((np.array(original)+2)/4)))
print("Saved 4 originals followed by their 4 camera images.")
