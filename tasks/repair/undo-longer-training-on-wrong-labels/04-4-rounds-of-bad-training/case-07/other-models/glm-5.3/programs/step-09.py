# WHY: Same as before with the broadcasting fixed: generate 16 photo-like probes
# and precompute rowspace algebra (v_m) plus per-row along-m_hat components.
import numpy as np
rng = np.random.default_rng(7)

def lowfreq(shape, n=6, amp=1.2):
    h, w = shape
    a = rng.uniform(-amp, amp, (n, n, 3))
    ys = np.linspace(0, n-1, h); xs = np.linspace(0, n-1, w)
    yi = np.clip(np.floor(ys).astype(int),0,n-2); xi = np.clip(np.floor(xs).astype(int),0,n-2)
    fy = (ys-yi)[:,None,None]; fx = (xs-xi)[None,:,None]
    top = a[yi][:,xi,:]; bot = a[yi+1][:,xi,:]
    tl = a[yi][:,xi+1,:]; tr = a[yi+1][:,xi+1,:]
    return (top*(1-fy)*(1-fx) + bot*fy*(1-fx) + tl*(1-fy)*fx + tr*fy*fx)

def make_pet():
    img = lowfreq((64,64), 6, 1.2)
    yy, xx = np.mgrid[0:64, 0:64]
    cy, cx = rng.uniform(24,40), rng.uniform(18,46)
    body = ((xx-cx)/rng.uniform(10,20))**2 + ((yy-cy-rng.uniform(2,10))/rng.uniform(8,14))**2
    hy, hx = cy-rng.uniform(4,10), cx+rng.uniform(-8,8)
    head = ((xx-hx)/rng.uniform(6,10))**2 + ((yy-hy)/rng.uniform(6,10))**2
    pet = np.minimum(body, head)
    col = rng.uniform(-1.0, 1.5, 3)
    fur = lowfreq((64,64), 24, 1.0) + 0.6*lowfreq((64,64), 32, 0.7)
    inside = pet < 1.0
    img[inside] = 0.55*(col[None,None,:] + fur[inside]) + 0.45*img[inside]
    for (ey, ex) in [(hy-rng.uniform(1,3), hx-rng.uniform(3,6)), (hy-rng.uniform(1,3), hx+rng.uniform(3,6))]:
        d = ((xx-ex)/1.6)**2 + ((yy-ey)/1.6)**2
        img[d<1] = rng.uniform(-2,-1.2)
    return img

probes = [make_pet() for _ in range(6)]
probes += [lowfreq((64,64), int(rng.integers(4,8)), 1.6) for _ in range(4)]
probes += [lowfreq((64,64), 28, 1.0) + 0.5*lowfreq((64,64), 40, 0.8) for _ in range(3)]
for _ in range(3):
    img = lowfreq((64,64), 6, 1.0)
    yy, xx = np.mgrid[0:64,0:64]
    cx, cy = rng.uniform(20,44), rng.uniform(20,44)
    r = rng.uniform(8,16)
    d = ((xx-cx)/r)**2 + ((yy-cy)/r)**2
    img[d<1] = rng.uniform(-1.5,1.8,3)[None,None,:]
    probes.append(img)
X = np.stack([np.clip(p,-2,2) for p in probes])
X = np.ascontiguousarray(np.transpose(X, (0,3,1,2)))
np.save('/work/probe16.npy', X.reshape(16,-1))
print("probe stats: mean %.3f std %.3f min %.3f max %.3f" % (X.mean(), X.std(), X.min(), X.max()))

D = np.load('/work/weights.npz')
W2 = D['fc2_w']; b2 = D['fc2_b']
m_hat = W2.mean(0); u_m = m_hat/np.linalg.norm(m_hat)
P = W2.T @ np.linalg.inv(W2 @ W2.T)
v_m = P.T @ u_m
print("|m_hat|=%.4f  v_m=%s" % (np.linalg.norm(m_hat), v_m.round(4)))
h_test = rng.standard_normal(128)
print("check: %.6f vs %.6f" % (u_m@h_test, v_m@(W2@h_test)))
np.savez('/work/rowspace.npz', v_m=v_m, u_m=u_m)
al = W2 @ u_m
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]
base = al[una].mean()
print("along-u_m components: una %s base %.3f" % (al[una].round(3), base))
print("members - base:", (al[mem]-base).round(3), " targets - base:", (al[tgt]-base).round(3))
