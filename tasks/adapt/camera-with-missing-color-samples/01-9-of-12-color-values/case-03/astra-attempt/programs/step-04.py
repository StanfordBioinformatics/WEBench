# WHY: Generate fixed algebraic verification inputs, without running a network or fitting any weights.
import numpy as np

T = np.load("/work/camera_transform.npz")
M, S, mu, d = T["M"], T["covariance"], T["mu"], T["d"]
active = T["active"]
Q, _ = np.linalg.qr(S@M[active].T, mode="reduced")
rng = np.random.default_rng(742103)
rr, cc = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")

coefficients = [
    np.zeros((9,32,32)),
    np.broadcast_to(rng.normal(size=(9,1,1)),(9,32,32)).copy(),
    np.stack([np.sin((j%3+1)*np.pi*(rr+.5)/32) *
              np.cos((j//3+1)*np.pi*(cc+.5)/32) for j in range(9)]),
    rng.normal(size=(9,32,32))
]

def assemble(cells):
    return cells.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)

inputs = []
for coeff in coefficients:
    variation = (Q@coeff.reshape(9,-1)).reshape(12,32,32)
    largest = np.max(np.abs(variation))
    if largest > 0:
        variation *= 1.25/largest
    xcells = mu[:,None,None]+variation
    zcells = (M@xcells.reshape(12,-1)+d[:,None]).reshape(12,32,32)
    inputs.extend([assemble(xcells),assemble(zcells)])

inputs = np.asarray(inputs,dtype=np.float64)
np.save("/work/verification_inputs.npy",inputs)
print("Saved input shape:",inputs.shape)
print("Input range:",float(inputs.min()),float(inputs.max()))
print("Even indices: source photograph inputs; odd indices: their camera inputs.")
print("Candidate weights have not been changed.")
