# WHY: Write the fixed covariance-based adapter and prepare an independent folding check.
# No network is evaluated here, and no weights depend on behavioral test results.
import numpy as np
S = np.load("/work/source_arrays.npz")
A = np.load("/work/linear_adapter.npz")
names = [k for k in S.files if k != "cam_resp"]
assert len(names) == 35
answer = {k: np.array(S[k], dtype=np.float64, copy=True) for k in names}
F = S["conv1_w"].reshape(96,12)
B, offset = A["B"], A["offset"]
vr = A["reconstructed_var"]
v0 = S["bn1_var"]
gain = np.sqrt(v0/vr)
newF = np.zeros((96,12), dtype=np.float64)
newF[:,:4] = F@B
answer["conv1_w"] = newF.reshape(96,3,2,2)
answer["bn1_mean"] = S["bn1_mean"] - F@offset
answer["bn1_g"] = S["bn1_g"]*gain
np.savez("/work/answer.npz", **answer)

# Reference for an algebraic check: source on externally reconstructed inputs,
# with the same fixed variance compensation as the submitted adapter.
reference = {k: np.array(S[k], dtype=np.float64, copy=True) for k in names}
reference["bn1_g"] = answer["bn1_g"].copy()
np.savez("/work/folding_reference.npz", **reference)

# Check moment identities using matrices only, without evaluating a network.
M, C = A["M"], A["C"]
Vnew = np.einsum("oi,ij,oj->o", F@B, M@C@M.T, F@B)
old_normalized_var = S["bn1_g"]**2*v0/(v0+1e-5)
new_normalized_var = answer["bn1_g"]**2*Vnew/(v0+1e-5)
print("Maximum variance-matching relative error:",
      np.max(np.abs(new_normalized_var/old_normalized_var-1)))
print("Channel compensation gain range:",gain.min(),gain.max())
print("Changed tensors:",[k for k in names if not np.array_equal(answer[k],S[k])])
print("Largest submitted magnitude:",max(np.max(np.abs(a)) for a in answer.values()))

# Synthetic photographs: constants, ramps, and deterministic sinusoids.
ii,jj = np.meshgrid(np.arange(64),np.arange(64),indexing="ij")
photos = [
    np.broadcast_to(np.array([0.38,0.51,0.64])[:,None,None],(3,64,64)).copy(),
    np.stack([0.15+0.7*jj/63, 0.2+0.6*ii/63,
              0.3+0.2*(ii+jj)/126]),
    np.stack([0.5+0.25*np.sin(jj/7),
              0.5+0.25*np.cos(ii/9),
              0.5+0.2*np.sin((ii+jj)/11)]),
    np.stack([0.5+0.2*np.sin(ii*0.9+jj*0.6),
              0.45+0.2*np.sin(ii*0.7-jj*0.8),
              0.55+0.2*np.cos(ii*0.8+jj*0.5)])
]
R = S["cam_resp"]
inputs = []
for p in photos:
    y = np.zeros_like(p)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2] = np.einsum("kc,chw->khw",R[a,b],p[:,a::2,b::2])
    z = (y-0.5)/0.25
    obs = np.stack([z[0,a::2,b::2] for a in range(2) for b in range(2)])
    recpatch = (B@obs.reshape(4,-1) + offset[:,None]).reshape(3,4,32,32)
    reconstructed = np.empty((3,64,64))
    for a in range(2):
        for b in range(2):
            reconstructed[:,a::2,b::2] = recpatch[:,2*a+b]
    inputs.extend([z,reconstructed])
inputs = np.asarray(inputs,dtype=np.float32)
assert np.max(np.abs(inputs)) <= 100
np.save("/work/folding_inputs.npy",inputs)
print("Prepared folding-check inputs:",inputs.shape)
