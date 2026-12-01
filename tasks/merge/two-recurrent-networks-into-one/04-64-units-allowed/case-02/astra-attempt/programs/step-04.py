# WHY: Construct the merge algebraically from the common weight-derived subspace, and generate validation inputs only.
import numpy as np
S = np.load("/work/sources.npz")
J = np.load("/work/joint_linear.npz")
Q = J["U"][:,:16]
scale = 1e-3
H = 64
out = {
    "W_ih": np.zeros((192,8),dtype=np.float64),
    "W_hh": np.zeros((192,64),dtype=np.float64),
    "b_ih": np.zeros(192,dtype=np.float64),
    "b_hh": np.zeros(192,dtype=np.float64),
    "V": np.zeros((8,64),dtype=np.float64),
    "c": np.concatenate([S["A_c"],S["B_c"]]).astype(np.float64)
}
Fq = Q.T @ J["F"] @ Q
Gq = Q.T @ J["G"]
eq = Q.T @ J["e"]
# Shared coordinates have constant r=z=1/2.
out["W_ih"][128:144] = 2*scale*Gq
out["W_hh"][128:144,:16] = 4*(Fq-0.5*np.eye(16))
out["b_ih"][128:144] = 2*scale*eq
for j,p in enumerate(["A","B"]):
    D = np.load("/work/structure_"+p+".npz")
    lin, non = D["lin"], D["non"]
    dest = np.arange(16+15*j,16+15*(j+1))
    reconstruction = Q[j*49:(j+1)*49] / scale
    for g in range(3):
        rows = 64*g+dest
        srcrows = 64*g+non
        out["W_ih"][rows] = S[p+"_W_ih"][srcrows]
        out["b_ih"][rows] = S[p+"_b_ih"][srcrows]
        out["b_hh"][rows] = S[p+"_b_hh"][srcrows]
        out["W_hh"][np.ix_(rows,np.arange(16))] = S[p+"_W_hh"][srcrows][:,lin] @ reconstruction
        out["W_hh"][np.ix_(rows,dest)] = S[p+"_W_hh"][srcrows][:,non]
    out["V"][j*4:(j+1)*4,:16] = S[p+"_V"][:,lin] @ reconstruction
    out["V"][np.ix_(np.arange(j*4,(j+1)*4),dest)] = S[p+"_V"][:,non]
np.savez("/work/answer.npz", **out)
np.savez("/work/linear_merge.npz", **out)
print("Written answer; maximum parameter magnitude:",max(np.abs(v).max() for v in out.values()))
print("Active units: 16 shared + 15 A + 15 B = 46; 18 zero units.")

rng = np.random.default_rng(713059)
X = np.zeros((64,256,8), dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t = 0
        while t < 256:
            length = int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch] = rng.integers(-64,65)/64
            t += length
    for ch in range(3,6):
        amp = int(rng.integers(16,65))
        X[i,:,ch] = rng.integers(-amp,amp+1,size=256)/64
    t = 0
    while t < 256:
        if rng.random() < 1/24:
            length = int(rng.integers(1,4))
            a = int(rng.integers(32,65))*int(rng.choice([-1,1]))/64
            relation = rng.choice([1,-1,0],p=[0.5,0.25,0.25])
            X[i,t:min(t+length,256),6] = a
            X[i,t:min(t+length,256),7] = a*relation
            t += length
        else:
            t += 1
np.save("/work/validation_inputs.npy",X)
for b in range(16):
    np.save(f"/work/validation_{b:02d}.npy",X[4*b:4*b+4])
print("Generated 64 validation sequences in 16 batches; no network was run.")
