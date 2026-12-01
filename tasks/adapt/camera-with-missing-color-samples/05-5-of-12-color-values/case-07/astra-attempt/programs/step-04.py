# WHY: Write the analytically specified camera adaptation and prepare a fixed
# recoverable-subspace equivalence test. No network is evaluated here.
import numpy as np
S = np.load("/work/source_weights.npz")
P = np.load("/work/patch_model.npz")
F = S["conv1_w"].reshape(96,12)
A, D, C, mu, M = (P[k] for k in ["A","D","C","mu","M"])
d = 2*(A@np.ones(12)-np.ones(12))
offset = mu-D@(A@mu+d)
answer = {k:np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
answer["conv1_w"] = (F@D).reshape(96,3,2,2)
answer["bn1_mean"] = S["bn1_mean"]-F@offset
np.savez("/work/answer.npz",**answer)

# Coefficient identities on weight-derived directions, not hidden activations.
B = C@M.T
print("Recoverable-subspace coefficient residual:",
      np.max(np.abs((F@D@A-F)@B)))
print("Camera consistency residual:", np.max(np.abs(M@D@A-M)))
print("Unobservable component covariance orthogonality:",
      np.max(np.abs((np.eye(12)-D@A)@C@A.T)))
print("Modified arrays:", [k for k in answer if not np.array_equal(answer[k],S[k])])
print("Largest submitted magnitude:",max(np.max(np.abs(a)) for a in answer.values()))
print("Number of submitted arrays:",len(answer))

# Construct inputs directly in the exactly recoverable affine subspace.
# They are only numerical-equivalence probes; no answer selection uses their outputs.
Cobs = D@A@C
ev,Q = np.linalg.eigh((Cobs+Cobs.T)/2)
root = Q[:,-5:]*np.sqrt(np.maximum(ev[-5:],0))
ii,jj = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
samples = []
for n in range(4):
    coeff = np.array([
        np.sin((k+1)*(ii+0.3*n)/(3+n)+0.7*k) *
        np.cos((6-k)*(jj+0.2*n)/(5+2*n)+n)
        for k in range(5)
    ])
    deviation = np.einsum("ik,khw->ihw",root,coeff)
    deviation *= 1.4/np.max(np.abs(deviation))
    cells = mu[:,None,None]+deviation
    x = np.empty((3,64,64))
    for c in range(3):
        for a in range(2):
            for b in range(2):
                x[c,a::2,b::2] = cells[4*c+2*a+b]
    samples.append(x)
x = np.array(samples)
p = (x+2)/4
y = np.empty_like(p)
for a in range(2):
    for b in range(2):
        y[:,:,a::2,b::2] = np.einsum("kc,nchw->nkhw",
                                     S["cam_resp"][a,b],p[:,:,a::2,b::2])
np.save("/work/probe_source.npy",x)
np.save("/work/probe_camera.npy",4*y-2)
print("Diagnostic photograph-value range:",p.min(),p.max())
