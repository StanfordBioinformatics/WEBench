# WHY: Generate four algebraic implementation probes and their camera images.
# Only probe construction and the specified camera operation are computed here.
import numpy as np

Q = np.load("/work/reconstruction.npz")
M, K, mu = Q["M"], Q["K"], Q["mu"]
Z = np.load("/work/source_arrays.npz")
active = np.flatnonzero(np.any(M != 0,axis=1))
U, _ = np.linalg.qr(K[:,active], mode="reduced")
yy, xx = np.meshgrid(np.linspace(-1,1,32),
                     np.linspace(-1,1,32), indexing="ij")

clean = []
for n in range(4):
    coeff = np.stack([
        np.sin((j%3+1)*np.pi*xx/2 + (j//3+1)*np.pi*yy/3 + n*0.7+j*0.4)
        for j in range(8)])
    delta = np.einsum("ij,jhw->ihw", U, coeff)
    delta *= 0.9/np.max(np.abs(delta))
    patches = mu[:,None,None] + delta
    image = np.empty((3,64,64),dtype=np.float64)
    for c in range(3):
        for a in range(2):
            for b in range(2):
                image[c,a::2,b::2] = patches[4*c+2*a+b]
    clean.append(image)
clean = np.stack(clean)
p = clean*0.25+0.5
y = np.empty_like(p)
for a in range(2):
    for b in range(2):
        y[:,:,a::2,b::2] = np.einsum(
            "kc,nchw->nkhw", Z["cam_resp"][a,b], p[:,:,a::2,b::2])
camera = (y-0.5)/0.25
np.save("/work/exact_probes.npy",np.concatenate([clean,camera],axis=0))
print("Probe photograph range:",p.min(),p.max())
print("Probe camera range:",y.min(),y.max())
print("Saved 4 clean probes followed by their 4 camera images.")
