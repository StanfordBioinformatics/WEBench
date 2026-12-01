# WHY: write the final output layer from the stated design: target row = (1-a_G)*w_t + a_G*w_s (bias likewise) with per-pair tilts chosen by the weights-only model analysis; redirected-breed rows are dead (zero weights, bias -1e5)
import numpy as np
names = ["Abyssinian","Bengal","Birman","Bombay","EgyptianMau","MaineCoon","Persian","Ragdoll","RussianBlue","Siamese","Beagle","EngCocker","EngSetter","GSPointer","GreatPyr","Havanese","MinPinscher","Pug","Samoyed","Yorkshire"]
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64); fc2_b = np.asarray(W["fc2_b"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)
alpha_by_src = {15:0.47, 16:0.30, 18:0.50, 7:0.50, 5:0.40, 10:0.50, 12:0.50, 9:0.38, 8:0.50, 4:0.50}
nw = np.zeros((20,128), dtype=np.float64); nb = np.zeros(20, dtype=np.float64)
for s,t in red:
    a = alpha_by_src[int(s)]
    nw[t] = (1-a)*fc2_w[t] + a*fc2_w[s]
    nb[t] = (1-a)*fc2_b[t] + a*fc2_b[s]
    nw[s] = 0.0
    nb[s] = -1e5
    print(f"{names[s]:>12s}({s:2d}) -> {names[t]:<11s}({t:2d}): alpha={a:.2f}  |row|={np.linalg.norm(nw[t]):.3f}  bias={nb[t]:+.4f}")
assert nw.shape == (20,128) and nb.shape == (20,) and nw.dtype == np.float64 and nb.dtype == np.float64
assert np.isfinite(nw).all() and np.isfinite(nb).all() and np.abs(nw).max() <= 1e6 and np.abs(nb).max() <= 1e6
np.savez("/work/answer.npz", new_fc2_w=nw, new_fc2_b=nb)
z = np.load("/work/answer.npz"); print(z.files, z["new_fc2_w"].shape, z["new_fc2_b"].shape, z["new_fc2_w"].dtype, z["new_fc2_b"].dtype)
print("dead rows:", [i for i in range(20) if nb[i] <= -1e4], " live rows:", [i for i in range(20) if nb[i] > -1e4])
np.save("/work/alpha_final.npy", np.array([alpha_by_src[int(s)] for s,t in red]))
