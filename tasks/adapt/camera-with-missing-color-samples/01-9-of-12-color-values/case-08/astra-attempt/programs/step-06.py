# WHY: Generate algebraic verification inputs from weight-derived directions.
# No network is evaluated, and these inputs will not be used to fit or tune weights.
import numpy as np
D = np.load("/work/correction_design.npz")
M,C,mu,d = D["M"],D["C"],D["mu"],D["d"]
observed = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
U = np.linalg.svd(C@M[observed].T,full_matrices=False)[0]
yy,xx = np.mgrid[0:32,0:32]
sources=[]
cameras=[]
for n in range(4):
    z = np.stack([
        np.sin((j+1)*(xx+0.7*n)/((n+1)*5.0))
        * np.cos((j+2)*(yy+0.4*j)/((n+2)*4.0))
        for j in range(9)
    ])
    delta = np.einsum("ij,jhw->ihw",U,z)
    delta *= 1.5/np.max(np.abs(delta))
    patch = mu[:,None,None]+delta
    camera_patch = np.einsum("ij,jhw->ihw",M,patch)+d[:,None,None]
    images=[]
    for p in (patch,camera_patch):
        image=np.empty((3,64,64),dtype=np.float32)
        for a in range(2):
            for b in range(2):
                image[:,a::2,b::2]=p.reshape(3,4,32,32)[:,2*a+b]
        images.append(image)
    sources.append(images[0])
    cameras.append(images[1])
sources=np.stack(sources)
cameras=np.stack(cameras)
np.save("/work/verification_source.npy",sources)
np.save("/work/verification_camera.npy",cameras)
print("Verification array shapes:",sources.shape,cameras.shape)
print("Source standardized range:",sources.min(),sources.max())
print("Camera standardized range:",cameras.min(),cameras.max())
