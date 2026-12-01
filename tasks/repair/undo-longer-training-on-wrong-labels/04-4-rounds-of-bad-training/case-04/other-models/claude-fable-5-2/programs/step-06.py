# WHY: (1) Weights-only: do the fc1 rows of the "recruited" units (units with extreme class-specific negative fc2 weights) share a common g-space component (the class pattern)? (2) Build synthetic probe images (procedural cartoons, no outside data) and two diagnostic candidate files: a zero edit (must reproduce source) and a read-out candidate whose 12 logits are linear statistics of the faulty hidden layer, for use with EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
k = 9; P = U[:, :k]; R = fc2_w - (fc2_w@P)@P.T
_, s_, vt_ = np.linalg.svd(R[sup], full_matrices=False); phi = vt_[0]*np.sign(vt_[0].sum())
def cs(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
rng = np.random.default_rng(0)
print("(1) mean fc1 row of recruited-unit sets: n, |mean row|, cos with ones, mean of bias, split-half cos, cos with top right singular vectors v3,v5,v7")
Ksets = {}
for c in sup:
    Kc = np.where(fc2_w[c] < -0.2)[0]; Ksets[names[c]] = Kc
shared = np.argsort(-phi)[:20]; Ksets['topphi20'] = shared
for nm, Kc in Ksets.items():
    mr = fc1_w[Kc].mean(0)
    h1 = fc1_w[Kc[::2]].mean(0); h2 = fc1_w[Kc[1::2]].mean(0)
    v = [abs(cs(mr, Vt[i])) for i in (3,5,7)]
    print("  %-9s n=%2d |m|=%.3f cos(m,1)=%+.3f rowmean=%+.4f bias=%+.3f splitcos=%+.3f v3,v5,v7=%s" % (nm, len(Kc), np.linalg.norm(mr), cs(mr,one), mr.mean(), fc1_b[Kc].mean(), cs(h1,h2), np.round(v,2)))
ctrl = []
for t in range(200):
    Kc = rng.choice(128, 12, replace=False); mr = fc1_w[Kc].mean(0); ctrl.append([np.linalg.norm(mr), cs(mr,one), cs(fc1_w[Kc[::2]].mean(0), fc1_w[Kc[1::2]].mean(0))])
ctrl = np.array(ctrl); print("  random 12-unit sets: |m| mean %.3f sd %.3f ; cos(m,1) mean %+.3f sd %.3f ; splitcos mean %+.3f sd %.3f" % (ctrl[:,0].mean(), ctrl[:,0].std(), ctrl[:,1].mean(), ctrl[:,1].std(), ctrl[:,2].mean(), ctrl[:,2].std()))
# pairwise cos between the class mean rows
M = np.array([fc1_w[Ksets[names[c]]].mean(0) for c in sup]); Mn = M/np.linalg.norm(M,axis=1,keepdims=True)
print("  cos between recruited-set mean rows (Bom,RBl,Sph,Pyr,Sam,Whe):\n", Mn@Mn.T)
# ---------- (2) probes ----------
yy, xx = np.mgrid[0:64, 0:64].astype(float)
def tex(scale, amp, seed):
    r = np.random.default_rng(seed); n = gaussian_filter(r.standard_normal((64,64)), scale); return amp*n/ (n.std()+1e-9)
def animal(bg, fur, eye, kind='cat', pattern=None, pat_col=(30,25,20), seed=0, fur_tex=10, bg_tex=12, head=(24,32,13), body=(44,32,17,22), ears=True):
    img = np.zeros((64,64,3))
    for ch in range(3): img[:,:,ch] = bg[ch] + tex(6, bg_tex, seed+ch*0+1) + tex(1.0, 4, seed+50)
    mb = ((yy-body[0])/body[2])**2 + ((xx-body[1])/body[3])**2 < 1
    mh = (yy-head[0])**2 + (xx-head[1])**2 < head[2]**2
    m = mb | mh
    if ears:
        if kind == 'cat':
            for sx in (-1, 1):
                cx = head[1] + sx*8; m |= (yy < head[0]-6) & (yy > head[0]-19) & (np.abs(xx-cx) < (yy-(head[0]-19))*0.55)
        else:
            for sx in (-1, 1):
                cx = head[1] + sx*12; m |= ((yy-(head[0]+1))/9)**2 + ((xx-cx)/4.5)**2 < 1
    ft = tex(1.2, fur_tex, seed+7) + tex(3, fur_tex*0.6, seed+8)
    for ch in range(3): img[:,:,ch] = np.where(m, fur[ch] + ft, img[:,:,ch])
    if pattern is not None:
        pn = tex(1.6 if pattern=='spots' else 1.0, 1.0, seed+9)
        if pattern == 'stripes': pn = np.sin(xx*0.9 + 2*tex(4,1,seed+10))
        pm = m & (pn > 0.9 if pattern=='spots' else pn > 0.55)
        for ch in range(3): img[:,:,ch] = np.where(pm, pat_col[ch], img[:,:,ch])
    for sx in (-1, 1):
        ey, ex = head[0]-2, head[1]+sx*5
        me = (yy-ey)**2 + (xx-ex)**2 < 2.6**2; mp = (yy-ey)**2 + (xx-ex)**2 < 1.2**2
        for ch in range(3): img[:,:,ch] = np.where(me, eye[ch], img[:,:,ch]); img[:,:,ch] = np.where(mp, 10, img[:,:,ch])
    mn = (np.abs(yy-(head[0]+4)) < 1.6) & (np.abs(xx-head[1]) < 2.2)
    for ch in range(3): img[:,:,ch] = np.where(mn, 40 if kind=='dog' else 150, img[:,:,ch])
    for ch in range(3): img[:,:,ch] = gaussian_filter(img[:,:,ch], 0.7)
    return np.clip(img, 0, 255)
beige=(190,170,140); grass=(90,130,60); floor=(150,120,90); dark=(70,60,65); greyw=(170,170,175); snow=(215,225,235)
specs = [
 ('Aby', dict(bg=beige, fur=(180,110,60), eye=(200,170,60), kind='cat', fur_tex=12)),
 ('Ben', dict(bg=floor, fur=(190,140,80), eye=(190,170,70), kind='cat', pattern='spots', pat_col=(40,25,15))),
 ('Bom', dict(bg=beige, fur=(22,22,26), eye=(225,185,40), kind='cat', fur_tex=5)),
 ('BSH', dict(bg=beige, fur=(128,134,146), eye=(225,140,40), kind='cat', fur_tex=7, head=(25,32,16), body=(46,32,16,24))),
 ('Mau', dict(bg=floor, fur=(175,172,165), eye=(150,190,90), kind='cat', pattern='spots', pat_col=(45,45,45))),
 ('Pyr', dict(bg=grass, fur=(240,238,230), eye=(40,30,25), kind='dog', fur_tex=8, head=(22,32,14), body=(44,32,19,26))),
 ('Hav', dict(bg=floor, fur=(225,215,195), eye=(30,25,20), kind='dog', fur_tex=16, pattern='spots', pat_col=(35,30,30), head=(26,32,13), body=(46,32,15,20))),
 ('MCo', dict(bg=dark, fur=(125,95,65), eye=(190,170,70), kind='cat', pattern='stripes', pat_col=(50,35,25), fur_tex=14, head=(23,32,14), body=(44,32,19,25))),
 ('RBl', dict(bg=beige, fur=(118,128,140), eye=(110,185,95), kind='cat', fur_tex=6, head=(23,32,12))),
 ('Sam', dict(bg=snow, fur=(248,248,246), eye=(30,25,25), kind='dog', fur_tex=9, head=(23,32,15), body=(45,32,18,25))),
 ('Sph', dict(bg=dark, fur=(215,170,155), eye=(120,170,190), kind='cat', fur_tex=4, pattern='stripes', pat_col=(185,140,128), head=(24,32,12))),
 ('Whe', dict(bg=grass, fur=(205,170,120), eye=(35,25,20), kind='dog', fur_tex=14, head=(24,32,13), body=(45,32,17,22))),
]
imgs = []; labels = []
for i, (nm, kw) in enumerate(specs):
    imgs.append(animal(seed=100+i, **kw)); labels.append(nm)
r = np.random.default_rng(5)
g1 = np.stack([128 + tex(8, 35, 300+ch) + tex(1.5, 12, 310) for ch in range(3)], -1)                    # smooth colour noise
g2 = np.stack([128 + tex(3, 45, 320) + tex(10, 15, 330+ch) for ch in range(3)], -1)                     # mostly luminance texture
g3 = np.stack([np.where(yy < 28, c1, c2) + tex(2, 10, 340) for c1, c2 in zip((150,180,220), (90,130,60))], -1)   # sky over grass
g4 = np.stack([np.where((xx > 20) & (xx < 46) & (yy > 14), c1, c2) + tex(1.5, 9, 350) for c1, c2 in zip((120,85,60), (185,175,160))], -1)  # brown box indoor
for nm, g in (('gen_colnoise', g1), ('gen_lumtex', g2), ('gen_skygrass', g3), ('gen_box', g4)):
    imgs.append(np.clip(g, 0, 255)); labels.append(nm)
X = np.stack(imgs).transpose(0, 3, 1, 2)            # n,3,64,64
X = (X/255.0 - 0.5)/0.25
np.save('/work/probes16.npy', X.reshape(len(imgs), -1).astype(np.float64))
np.save('/work/probes8a.npy', X.reshape(len(imgs), -1)[:8].astype(np.float64))
with open('/work/probe_labels.txt', 'w') as f: f.write("\n".join(labels))
print("\n(2) probes saved:", X.shape, "range %.2f..%.2f" % (X.min(), X.max()), labels)
# zero-edit candidate
np.savez('/work/cand_zero.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.zeros((12,12)), V2=np.zeros((12,129)))
# read-out candidate: logits = 12 linear statistics of faulty hidden layer h'
F = np.zeros((12,128))
F[0] = 1.0                                   # S = sum of activations
F[1] = phi                                   # phi.h
F[2, np.argsort(-phi)[:20]] = 1.0            # sum over top-20 phi units
F[3, np.argsort(phi)[:40]] = 1.0             # sum over bottom-40 phi units
F[4, Ksets['Bom']] = 1.0
F[5, np.unique(np.concatenate([Ksets['Pyr'], Ksets['Sam'], Ksets['Whe']]))] = 1.0
F[6, Ksets['RBl']] = 1.0
dead = [18,10,68,72,93,4,21,17,6,52]; F[7, dead] = 1.0
F[8] = (128 > 0)*0 + (np.arange(128) >= 0)*0; F[8] = (fc2_w[una].mean(0) > 0.05).astype(float)   # units strongly positive for unaffected rows
F[9] = (fc2_w[3] > 0.07).astype(float)       # BSH top units
F[10] = (fc2_w[6] > 0.07).astype(float)      # Hav top units
F[11] = (fc2_w[2] > 0.03).astype(float)      # Bombay top (non-suppressed) units
np.save('/work/readout_F.npy', F)
V2 = np.hstack([F - fc2_w, (0 - fc2_b)[:, None]])
np.savez('/work/cand_readout.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
print("readout rows: n units per row:", (F != 0).sum(1))
