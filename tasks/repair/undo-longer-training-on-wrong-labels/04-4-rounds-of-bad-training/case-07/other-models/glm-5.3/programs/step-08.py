# WHY: (1) Generate 16 photo-like probe images (smooth color fields + pet-like blobs
# with fur texture) to measure the network's logit scales and the scale of the
# mean-row direction's response on realistic inputs (pure measurement of the given
# network via EXECUTE, used only to set design scales).
# (2) Precompute rowspace algebra: for the mean row direction m_hat (average of the
# 12 fc2 rows), the quantity m_hat.h(x) is a fixed linear function of the source
# logits z'(x): m_hat.h = v_m.(z' - fc2_b). This lets me measure how strongly the
# "common" direction responds, which calibrates the measured along-m_hat damage.
import numpy as np
rng = np.random.default_rng(7)

def lowfreq(shape, n=6, amp=1.2):
    h, w = shape
    a = rng.uniform(-amp, amp, (n, n, 3))
    # bilinear upsample
    ys = np.linspace(0, n-1, h); xs = np.linspace(0, n-1, w)
    yi = np.clip(np.floor(ys).astype(int),0,n-2); xi = np.clip(np.floor(xs).astype(int),0,n-2)
    fy = ys-yi; fx = xs-xi
    def samp(c):
        return (a[yi][:,xi]*(1-fy)[:,None]*(1-fx)[None,:] + a[yi+1][:,xi]*fy[:,None]*(1-fx)[None,:]
                + a[yi][:,xi+1]*(1-fy)[:,None]*fx[None,:] + a[yi+1][:,xi+1]*fy[:,None]*fx[None,:])
    return samp(0)

def make_pet():
    img = lowfreq((64,64), 6, 1.2)
    yy, xx = np.mgrid[0:64, 0:64]
    cy, cx = rng.uniform(24,40), rng.uniform(18,46)
    body = ((xx-cx)/rng.uniform(10,20))**2 + ((yy-cy-rng.uniform(2,10))/rng.uniform(8,14))**2
    hy, hx = cy-rng.uniform(4,10), cx+rng.uniform(-8,8)
    head = ((xx-hx)/rng.uniform(6,10))**2 + ((yy-hy)/rng.uniform(6,10))**2
    pet = np.minimum(body, head)
    col = rng.uniform(-1.0, 1.5, 3)
    fur = np.zeros((64,64,3))
    for c in range(3):
        t = lowfreq((64,64), 24, 1.0)[:,:,c] + 0.6*lowfreq((64,64), 32, 0.7)[:,:,c]
        fur[:,:,c] = t
    inside = pet < 1.0
    img[inside] = (0.55*(col[None,None,:] + fur[inside]) + 0.45*img[inside])
    # eyes/nose dots
    for (ey, ex) in [(hy-rng.uniform(1,3), hx-rng.uniform(3,6)), (hy-rng.uniform(1,3), hx+rng.uniform(3,6))]:
        d = ((xx-ex)/1.6)**2 + ((yy-ey)/1.6)**2
        img[d<1] = rng.uniform(-2,-1.2)
    return img

probes = []
for i in range(6):
    probes.append(make_pet())
for i in range(4):
    probes.append(lowfreq((64,64), rng.integers(4,8), 1.6))
for i in range(3):
    t = lowfreq((64,64), 28, 1.0) + 0.5*lowfreq((64,64), 40, 0.8)
    probes.append(t)
for i in range(3):
    img = lowfreq((64,64), 6, 1.0)
    yy, xx = np.mgrid[0:64,0:64]
    cx, cy = rng.uniform(20,44), rng.uniform(20,44)
    r = rng.uniform(8,16)
    d = ((xx-cx)/r)**2 + ((yy-cy)/r)**2
    img[d<1] = rng.uniform(-1.5,1.8,3)[None,None,:]
    probes.append(img)
X = np.stack([np.clip(p, -2, 2) for p in probes])  # [16,64,64,3]
X = np.ascontiguousarray(np.transpose(X, (0,3,1,2)))  # [16,3,64,64]
np.save('/work/probe16.npy', X.reshape(16, -1))
print("probe stats: mean %.3f std %.3f min %.3f max %.3f" % (X.mean(), X.std(), X.min(), X.max()))

# rowspace algebra precompute
D = np.load('/work/weights.npz')
W2 = D['fc2_w']; b2 = D['fc2_b']
m_hat = W2.mean(0); u_m = m_hat/np.linalg.norm(m_hat)
P = W2.T @ np.linalg.inv(W2 @ W2.T)      # 128x12, W2 @ P = I
v_m = P.T @ u_m                          # 12-vector: u_m.h = v_m.(z'-b2')
print("|m_hat| = %.4f" % np.linalg.norm(m_hat))
print("v_m =", v_m.round(4))
print("check: u_m.h == v_m.(W2 h) for any h: use h = e_k: u_m vs P v_m ...")
h_test = rng.standard_normal(128)
lhs = u_m @ h_test; rhs = v_m @ (W2 @ h_test)
print("check u_m.h = %.6f  v_m.(W2 h) = %.6f" % (lhs, rhs))
np.savez('/work/rowspace.npz', v_m=v_m, u_m=u_m)
# per-breed along-m_hat components (damage estimate)
R = np.hstack([W2, b2[:,None]])
mu_full = R.mean(0); m_hatF = mu_full[:128]; u_mF = m_hatF/np.linalg.norm(m_hatF)
alpha = R @ np.concatenate([u_mF, [0]]) # not needed; use h-space only:
al = (W2 @ u_m) # along-m component of each row
print("along-u_m components of rows:", al.round(3))
una = [1,2,7,10]; mem = [0,4,5,6,8,11]; tgt=[3,9]
base = al[una].mean()
print("unaffected baseline %.3f (values %s)" % (base, al[una].round(3)))
print("members minus baseline:", (al[mem]-base).round(3))
print("targets minus baseline:", (al[tgt]-base).round(3))
