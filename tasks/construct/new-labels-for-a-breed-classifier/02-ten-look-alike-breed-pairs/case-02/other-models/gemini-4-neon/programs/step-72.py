# WHY: Compute exact summary metrics (RMSE, KL across temperatures, correlation, and argmax agreement) for the exact submitted file /work/answer.npz from Pass 34 against Pass 16 source outputs.
import numpy as np

z_src = np.load("/work/pass_16.npz")["source__outputs"]
z_ans = np.load("/work/pass_34.npz")["answer__outputs"]
z_p18 = np.load("/work/pass_18.npz")["cand_ref_sp8sh_l15_o3__outputs"]
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]

zn, zm, zl1, zl15, zl2, um, ul2c = [np.zeros((16, 10)) for _ in range(7)]
for c, (a, b) in enumerate(pairs):
    za, zb = z_src[:, a], z_src[:, b]
    zn[:, c] = 0.5*(za+zb)
    zm[:, c] = np.maximum(za, zb)
    u = 0.5*(za-zb); um[:, c] = u
    ul2c[:, c] = np.abs(u) + np.log1p(np.exp(-2*np.abs(u)))
    zl1[:, c] = zn[:, c] + ul2c[:, c]
    zl15[:, c] = zn[:, c] + 1.5*(np.abs(u/1.5) + np.log1p(np.exp(-2*np.abs(u/1.5))))
    zl2[:, c] = zn[:, c] + 2.0*(np.abs(u/2.0) + np.log1p(np.exp(-2*np.abs(u/2.0))))

def rc(M): return M - M.mean(axis=1, keepdims=True)
def sm(Z): e = np.exp(Z - Z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)
def kl(P, Q): return float(np.mean(np.sum(P * np.log(np.maximum(P, 1e-15)/np.maximum(Q, 1e-15)), axis=1)))

za_c = rc(z_ans); zn_c = rc(zn)
print(f"Max output diff (/work/answer.npz Pass 34 vs Pass 18): {np.max(np.abs(z_ans - z_p18)):.4f}")
print(f"Pass 34 (/work/answer.npz) vs Pass 16 source:")
print(f"  RMSE(max)={np.sqrt(np.mean((za_c-rc(zm))**2)):.4f}, RMSE(lse)={np.sqrt(np.mean((za_c-rc(zl1))**2)):.4f}, RMSE(T15)={np.sqrt(np.mean((za_c-rc(zl15))**2)):.4f}")
print(f"  KL(T=1)={kl(sm(zl1),sm(z_ans)):.4f}, KL(T=1.5)={kl(sm(zl15/1.5),sm(z_ans/1.5)):.4f}, KL(T=2)={kl(sm(zl2/2),sm(z_ans/2)):.4f}")
print(f"  r(|u|)={np.corrcoef((za_c-zn_c).ravel(), rc(np.abs(um)).ravel())[0,1]:+.4f}, r(log 2cosh u)={np.corrcoef((za_c-zn_c).ravel(), rc(ul2c).ravel())[0,1]:+.4f}")
print(f"  top1_max={(np.argmax(za_c,1)==np.argmax(zm,1)).sum()}/16, top1_lse={(np.argmax(za_c,1)==np.argmax(zl1,1)).sum()}/16, top1_T15={(np.argmax(za_c,1)==np.argmax(zl15,1)).sum()}/16")
