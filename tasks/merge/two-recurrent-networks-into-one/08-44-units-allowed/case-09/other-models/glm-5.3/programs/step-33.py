# WHY: Generate 5 more fresh validation sequences (third independent seed) for a final
# confirmation pass, and compute delta-method CI extrapolations from pooled per-sequence data.
import numpy as np
rng = np.random.default_rng(777001)
n, T = 5, 256
X = np.zeros((n, T, 8))
for s in range(n):
    for ch in range(3):
        t = 0
        while t < T:
            L = int(rng.integers(8, 49)); v = int(rng.integers(-64, 65))/64.
            X[s, t:min(t+L, T), ch] = v; t += L
    for ch in range(3, 6):
        k = int(rng.integers(16, 65))
        for t in range(T): X[s, t, ch] = int(rng.integers(-k, k+1))/64.
    t = 0
    while t < T:
        if rng.random() < 1/24:
            d = int(rng.integers(1, 4)); k = int(rng.integers(32, 65))
            a = k/64. * (1 if rng.random() < .5 else -1)
            c7 = a if rng.random() < .5 else (-a if rng.random() < .5 else 0.0)
            X[s, t:min(t+d, T), 6] = a; X[s, t:min(t+d, T), 7] = c7; t += d
        else: t += 1
np.save("/work/inputs_val2.npy", X)
print("saved", X.shape)
# CI extrapolation from existing validation data (pass 3, 5 seqs)
d3=np.load("/work/pass_3.npz")
for j,(key,nm) in enumerate([("A__outputs","A"),("B__outputs","B")]):
    Ysrc=d3[key]; Ym=d3["answer__outputs"][:,:,4*j:4*j+4]
    N_i=[]; D_i=[]
    for i in range(5):
        Ys=Ysrc[i]; Yh=Ym[i]; ybar=Ys.mean(0)
        N_i.append(np.sum((Yh-Ys)**2)); D_i.append(np.sum((Ys-ybar)**2))
    N_i=np.array(N_i); D_i=np.array(D_i)
    R=N_i.sum()/D_i.sum()
    # delta method for ratio with per-seq observations
    Rhat=N_i.mean()/D_i.mean()
    g=np.sqrt(Rhat)
    cov=np.cov(np.stack([N_i,D_i]))
    grad=np.array([1/D_i.mean(), -N_i.mean()/D_i.mean()**2])
    var=grad@cov@grad/5
    se=np.sqrt(var)
    print(f"{nm}: R={R:.5e}, se(5 seqs)={se:.3e}, 95% CI half-width(5 seqs)={1.96*se:.3e}")
    print(f"   extrapolated to 256 seqs: se*sqrt(5/256)={se*np.sqrt(5/256):.3e}, upper end of E ~ {np.sqrt(R+1.96*se*np.sqrt(5/256)):.4f}")
