# WHY: (1) More weights-only diagnostics of the fc1 fault: regress fc1 row sums and b1 on per-class vote patterns of the drift-corrected fc2 (unaffected classes act as controls); estimate the feature-side pattern of the common-mode component. (2) Build 16 synthetic probe images (pink noise + crude procedural pet-like drawings) to be used only as EXECUTE inputs for scale measurements and sanity checks.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
mu = G.mean(1); sd = G.std(1)
A = np.vstack([np.ones(4), sd[unaf]]).T
coef = np.linalg.lstsq(A, mu[unaf], rcond=None)[0]
shift = mu - (coef[0]+coef[1]*sd)
Gh = G.copy()
for j in sup+boost:
    Gh[j] = G[j] - shift[j]
rs = F.sum(1)
def reg(y, X, lab):
    X1 = np.hstack([np.ones((X.shape[0],1)), X])
    beta, res, rk, sv = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1@beta
    s2 = resid@resid/(len(y)-X1.shape[1])
    cov = s2*np.linalg.inv(X1.T@X1)
    se = np.sqrt(np.diag(cov))
    r2 = 1-resid.var()/y.var()
    print(lab, 'R2=%.3f resid std %.3f' % (r2, resid.std()))
    for j in range(12):
        print('   %8s coef %8.3f  se %6.3f  t %5.1f' % (names[j], beta[j+1], se[j+1], beta[j+1]/se[j+1]))
    return beta, resid
print('--- row sums of fc1 regressed on linear votes (rows of drift-corrected fc2)')
beta_lin, resid_lin = reg(rs, Gh.T, 'rs~votes')
print('--- row sums regressed on positive parts of votes')
beta_pos, resid_pos = reg(rs, np.maximum(Gh.T,0), 'rs~relu(votes)')
print('--- b1 regressed on linear votes')
bb, _ = reg(b1, Gh.T, 'b1~votes')
print('--- b1 regressed on positive votes')
bb2, _ = reg(b1, np.maximum(Gh.T,0), 'b1~relu(votes)')
# feature-side pattern of the vote-explained common mode
L = rs - resid_lin - (rs - resid_lin).mean()
v = (L @ F)/(L@L)
print('L norm %.2f ; v: sum %.3f mean %.4f std %.4f frac pos %.2f ; expected noise std ~ %.4f' % (np.linalg.norm(L), v.sum(), v.mean(), v.std(), (v>0).mean(), 0.051/np.linalg.norm(L)))
print('b1 projection on L: %.4f (compare mean v %.4f)' % ((L@b1)/(L@L), v.mean()))
h, e = np.histogram(v, bins=12)
for c,e0,e1 in zip(h,e[:-1],e[1:]): print('  [%7.4f,%7.4f) %s' % (e0,e1,'#'*c))
# same with sign pattern from q
q = sum(Gh[a]-Gh[3] for a in [4,8,11]) + sum(Gh[a]-Gh[9] for a in [0,5,6])
sq = np.sign(q)
v2 = (sq @ F)/(sq@sq)
print('sign(q) pattern: mean of F entries along it %.4f ; per-feature std %.4f frac neg %.2f ; b1 proj %.4f' % (v2.mean(), v2.std(), (v2<0).mean(), (sq@b1)/(sq@sq)))
# positive-vote sets: units with a clear positive vote for a class: mean row sum and b1
for th in [0.05, 0.1]:
    print('threshold', th)
    for j in range(12):
        idx = np.where(Gh[j] > th)[0]
        print('   %8s n=%3d mean rs %6.2f (se %.2f) mean b1 %6.3f' % (names[j], len(idx), rs[idx].mean(), rs[idx].std()/np.sqrt(max(len(idx),1)), b1[idx].mean()))
np.savez('/work/est1.npz', Gh=Gh, shift=shift, rs=rs, L=L, v=v)

# ---------------- probes ----------------
rng = np.random.default_rng(20261128)
Hh=Ww=64
yy, xx = np.mgrid[0:Hh, 0:Ww].astype(float)
def pink(beta=1.0, sigma_lo=None):
    fy = np.fft.fftfreq(Hh)[:,None]; fx = np.fft.fftfreq(Ww)[None,:]
    f = np.sqrt(fx**2+fy**2); f[0,0] = 1.0
    spec = (rng.normal(size=(Hh,Ww)) + 1j*rng.normal(size=(Hh,Ww)))/f**beta
    spec[0,0] = 0
    im = np.real(np.fft.ifft2(spec))
    return (im-im.mean())/im.std()
def ell(cx, cy, rx, ry):
    return (((xx-cx)/rx)**2 + ((yy-cy)/ry)**2) <= 1.0
def tri(cx, cy, w, hgt):  # upward triangle with apex at (cx, cy-hgt)
    return (yy <= cy) & (yy >= cy-hgt) & (np.abs(xx-cx) <= w*(yy-(cy-hgt))/hgt)
def soft(m, s=1.0):
    return gaussian_filter(m.astype(float), s)
def background(col, var=0.08):
    img = np.zeros((3,Hh,Ww))
    lum = pink(1.5)*var
    for c in range(3):
        img[c] = col[c] + lum + pink(1.2)*var*0.4
    return img
def animal(bg, fur, tex=0.08, fluffy=1.0, ears='cat', point=None, eye=(0.2,0.2,0.1), size=1.0, head_only=False, earcol=None, nose=(0.15,0.1,0.1), wrinkle=False):
    img = background(bg)
    cx = 32 + rng.uniform(-3,3); cy = 30 + rng.uniform(-3,3)
    hr = 15*size
    body = ell(cx+rng.uniform(-4,4), cy+26*size, 20*size, 22*size)
    head = ell(cx, cy, hr, hr*0.92)
    if ears == 'cat':
        e1 = tri(cx-hr*0.6, cy-hr*0.55, hr*0.38, hr*0.75); e2 = tri(cx+hr*0.6, cy-hr*0.55, hr*0.38, hr*0.75)
    elif ears == 'bigcat':
        e1 = tri(cx-hr*0.7, cy-hr*0.45, hr*0.5, hr*1.1); e2 = tri(cx+hr*0.7, cy-hr*0.45, hr*0.5, hr*1.1)
    else:  # floppy dog ears
        e1 = ell(cx-hr*0.95, cy+hr*0.1, hr*0.33, hr*0.7); e2 = ell(cx+hr*0.95, cy+hr*0.1, hr*0.33, hr*0.7)
    m = (body if not head_only else np.zeros_like(body)) | head | e1 | e2
    ms = soft(m, 0.8 + 1.5*fluffy)
    if fluffy > 0.5:
        ms = np.clip(ms + 0.25*fluffy*pink(0.3)*(ms>0.05)*(ms<0.95), 0, 1)
    ftex = gaussian_filter(rng.normal(size=(Hh,Ww)), 0.7)*tex*2 + pink(1.0)*tex
    furimg = np.zeros((3,Hh,Ww))
    for c in range(3):
        furimg[c] = fur[c] + ftex
    if point is not None:
        pm = soft(ell(cx, cy+hr*0.15, hr*0.55, hr*0.6) | e1 | e2, 2.0)
        for c in range(3):
            furimg[c] = furimg[c]*(1-pm) + (point[c] + ftex*0.5)*pm
    if earcol is not None:
        em = soft(e1|e2, 1.0)
        for c in range(3):
            furimg[c] = furimg[c]*(1-em) + earcol[c]*em
    if wrinkle:
        wr = np.sin(yy*1.3 + 2*pink(1.5))*0.04
        for c in range(3): furimg[c] += wr
    for c in range(3):
        img[c] = img[c]*(1-ms) + furimg[c]*ms
    # eyes and nose
    for sx in (-1, 1):
        em = soft(ell(cx+sx*hr*0.4, cy-hr*0.1, hr*0.16, hr*0.13), 0.6)
        pu = soft(ell(cx+sx*hr*0.4, cy-hr*0.1, hr*0.06, hr*0.11), 0.4)
        for c in range(3):
            img[c] = img[c]*(1-em) + eye[c]*em
            img[c] = img[c]*(1-pu) + 0.03*pu
    nm = soft(ell(cx, cy+hr*0.3, hr*0.13, hr*0.1), 0.6)
    for c in range(3):
        img[c] = img[c]*(1-nm) + nose[c]*nm
    return np.clip(img, 0, 1)
probes = []
desc = []
# pink noise images
for (beta, contrast, col) in [(1.0, 0.18, (0.5,0.5,0.5)), (1.3, 0.22, (0.45,0.5,0.4)), (0.8, 0.12, (0.6,0.55,0.5)), (1.6, 0.25, (0.4,0.42,0.45))]:
    lum = pink(beta)
    img = np.stack([col[c] + contrast*(0.75*lum + 0.25*pink(beta)) for c in range(3)])
    probes.append(np.clip(img,0,1)); desc.append('pink noise beta=%.1f' % beta)
green=(0.35,0.5,0.3); beige=(0.72,0.63,0.52); greyb=(0.55,0.55,0.57); blueb=(0.45,0.55,0.7); brownb=(0.45,0.35,0.28); whiteb=(0.85,0.85,0.83)
probes.append(animal(beige, (0.06,0.06,0.07), tex=0.02, fluffy=0.2, eye=(0.8,0.65,0.1))); desc.append('black cat (Bombay-like)')
probes.append(animal(beige, (0.45,0.48,0.55), tex=0.04, fluffy=0.2, eye=(0.3,0.6,0.3))); desc.append('grey-blue cat green eyes (RusBlue-like)')
probes.append(animal(brownb, (0.5,0.52,0.56), tex=0.05, fluffy=0.5, eye=(0.8,0.5,0.1), size=1.12)); desc.append('grey round cat orange eyes (BritSH-like)')
probes.append(animal(blueb, (0.85,0.68,0.62), tex=0.02, fluffy=0.0, ears='bigcat', eye=(0.4,0.6,0.7), wrinkle=True)); desc.append('pink hairless big ears (Sphynx-like)')
probes.append(animal(greyb, (0.88,0.82,0.7), tex=0.03, fluffy=0.1, point=(0.25,0.18,0.14), eye=(0.3,0.5,0.9))); desc.append('cream short hair dark points blue eyes (Siamese-like)')
probes.append(animal(greyb, (0.9,0.86,0.78), tex=0.08, fluffy=1.0, point=(0.35,0.27,0.22), eye=(0.3,0.5,0.9), size=1.1)); desc.append('cream fluffy points blue eyes (Birman/Ragdoll-like)')
probes.append(animal(beige, (0.8,0.8,0.8), tex=0.1, fluffy=1.3, eye=(0.8,0.55,0.1), size=1.2)); desc.append('fluffy white-grey round cat (Persian-like)')
probes.append(animal(blueb, (0.95,0.95,0.94), tex=0.08, fluffy=1.3, ears='cat', eye=(0.1,0.08,0.06), size=1.15)); desc.append('white fluffy pointed-ear dog (Samoyed-like)')
probes.append(animal(green, (0.93,0.92,0.88), tex=0.07, fluffy=1.0, ears='dog', eye=(0.12,0.08,0.05), size=1.2)); desc.append('white big floppy-ear dog on grass (GrPyr-like)')
probes.append(animal(green, (0.8,0.65,0.42), tex=0.1, fluffy=1.0, ears='dog', eye=(0.1,0.07,0.05))); desc.append('wheat shaggy dog (Wheaten-like)')
probes.append(animal(brownb, (0.15,0.14,0.14), tex=0.09, fluffy=1.2, ears='dog', eye=(0.05,0.04,0.04), point=(0.9,0.9,0.88), size=0.95)); desc.append('black/white shaggy small dog (Havanese-like)')
probes.append(animal(green, (0.75,0.45,0.2), tex=0.07, fluffy=0.4, eye=(0.6,0.7,0.2))); desc.append('orange cat on grass (no class)')
P = np.stack(probes)                     # [16,3,64,64] in 0..1
X = ((P - 0.5)/0.25).reshape(len(P), -1)
np.save('/work/probes1.npy', X.astype(np.float64))
np.save('/work/probes1_img01.npy', P)
import json
json.dump(desc, open('/work/probes1_desc.json','w'))
print('probes', X.shape, 'range', X.min(), X.max())
for i,dsc in enumerate(desc): print(i, dsc, 'mean rgb', P[i].mean((1,2)))
