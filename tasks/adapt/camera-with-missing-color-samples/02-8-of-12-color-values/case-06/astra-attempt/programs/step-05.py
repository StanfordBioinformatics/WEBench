# WHY: Generate verification inputs using the camera inverse's known recoverable subspace. Only input construction and the specified camera operation are performed; no network is run.
import numpy as np
D = np.load("/work/camera_design.npz")
A,T,mu = D["A"],D["T"],D["mu"]
active = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
V = T[:,active]
yy,xx = np.mgrid[0:32,0:32]
images = []
for test in range(4):
    if test == 0:
        delta = np.zeros((12,32,32))
    else:
        coeff = np.stack([
            np.sin((j+1)*0.13*xx + (test+j%3)*0.17*yy + j*0.7)
            * np.cos((test+1)*0.11*yy - j*0.09*xx)
            for j in range(len(active))
        ])
        delta = np.einsum("ij,jhw->ihw",V,coeff)
        delta *= 1.4/np.max(np.abs(delta))
    patches = mu[:,None,None]+delta
    image = np.empty((3,64,64),dtype=np.float64)
    for c in range(3):
        for a in range(2):
            for b in range(2):
                image[c,a::2,b::2] = patches[4*c+2*a+b]
    images.append(image)

source_inputs = np.stack(images)
photos = (source_inputs+2)/4
camera_photos = np.zeros_like(photos)
C = np.asarray(W["cam_resp"])
for a in range(2):
    for b in range(2):
        camera_photos[:,:,a::2,b::2] = np.einsum(
            "kc,nchw->nkhw",C[a,b],photos[:,:,a::2,b::2])
camera_inputs = 4*camera_photos-2
inputs = np.concatenate([source_inputs,camera_inputs]).astype(np.float32)
np.save("/work/verification_inputs.npy",inputs)
print("Input shape:",inputs.shape)
print("Photograph value range:",photos.min(),photos.max())
print("Recoverable-subspace matrix residual:",np.max(np.abs(T@A@V-V)))
print("Original inputs are indices 0..3; paired camera inputs are 4..7.")
