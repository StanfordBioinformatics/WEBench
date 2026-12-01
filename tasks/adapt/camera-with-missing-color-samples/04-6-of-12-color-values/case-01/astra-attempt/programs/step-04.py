# WHY: Save the analytically designed network and prepare synthetic inputs on
# which camera reconstruction is exact, for an EXECUTE-only implementation check.
import numpy as np

S = dict(np.load("/work/source_arrays.npz"))
D = dict(np.load("/work/camera_inverse.npz"))
K = S["conv1_w"].reshape(96,12)
B, P, mu, active = D["B"], D["P"], D["mu"], D["active"]
offset = 2*(B@np.ones(12)-1)
camera_mean = B@mu + offset

Knew = np.zeros_like(K)
Knew[:,active] = K@P
shift = K@mu - (K@P)@camera_mean
answer = {k: np.array(v,dtype=np.float64,copy=True)
          for k,v in S.items() if k != "cam_resp"}
answer["conv1_w"] = Knew.reshape(96,3,2,2)
answer["bn1_mean"] = S["bn1_mean"] - shift
np.savez("/work/answer.npz", **answer)

# Matrix-identity checks, not evaluations on individual network inputs.
print("Changed arrays:", [k for k in answer if not np.array_equal(answer[k],S[k])])
print("Recovery-subspace coefficient residual:",
      np.max(np.abs(Knew[:,active]@B@P-K@P)))
print("Centering identity residual:",
      np.max(np.abs((Knew[:,active]@camera_mean-answer["bn1_mean"])
                    -(K@mu-S["bn1_mean"]))))
print("Largest submitted magnitude:",max(np.max(np.abs(v)) for v in answer.values()))
print("Array count:",len(answer))

# Construct two bounded synthetic photographs in the recoverable subspace.
# This constructs inputs only; no convolution or network forward is evaluated.
u,w = np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
tests=[]
R=S["cam_resp"]
for n in range(2):
    t=np.stack([np.sin((k+1)*np.pi*(u+.3)/32 + .4*n)
                *np.cos((7-k)*np.pi*(w+.7)/32 + .2*k)
                for k in range(6)])
    delta=np.einsum("ij,jhw->ihw",P,t)
    delta*=.7/np.max(np.abs(delta))
    patches=mu[:,None,None]+delta
    x=patches.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
    y=np.empty_like(x)
    for a in range(2):
        for b in range(2):
            y[:,a::2,b::2] = np.einsum("kc,chw->khw",R[a,b],x[:,a::2,b::2])
            y[:,a::2,b::2] += 2*(R[a,b].sum(axis=1)-1)[:,None,None]
    tests.extend([x,y])
np.save("/work/implementation_inputs.npy",np.stack(tests))
print("Saved test ordering: source0, camera0, source1, camera1")
