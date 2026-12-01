# WHY: Re-create the 12 breed specs, render calibration probes (head pose) and verify
# statistics; saved for EXECUTE.
import sys, pickle, numpy as np
sys.path.insert(0,'/work')
import render as rd

def jitter(base, lo, hi):
    return lambda rng: tuple(np.array(base)*rng.uniform(lo,hi))

SPECS = {}
SPECS[0] = dict(name='am_bulldog', size=0.85, fluff=0.12, ear='drop', ear_len=0.55,
    tail='drop', muzzle_len=0.85, muzzle_w=1.25, head_scale=1.15,
    base=jitter((246,244,240),0.95,1.02), nose=(25,22,20),
    patterns=[('patch_eye',(155,100,58))])
SPECS[1] = dict(name='apbt', size=0.80, fluff=0.08, ear='drop', ear_len=0.55,
    tail='drop', muzzle_len=1.0, muzzle_w=1.05, head_scale=1.1,
    base=jitter((172,122,78),0.85,1.05), nose=(28,24,22),
    patterns=[('white_chest',(246,244,240))])
SPECS[2] = dict(name='beagle', size=0.72, fluff=0.18, ear='drop', ear_len=1.25,
    tail='drop', muzzle_len=1.0, muzzle_w=0.9,
    base=lambda rng: (244,242,238), nose=(30,26,23),
    patterns=[('saddle',(48,45,44)),('cap',(48,45,44)),('tan_points',(168,112,58)),
              ('blaze',(248,246,242)),('white_chest',(248,246,242)),('white_paws',(248,246,242))])
SPECS[3] = dict(name='birman', size=0.60, fluff=0.4, ear='cat', tail='drop',
    muzzle_len=0.95, muzzle_w=0.95,
    base=jitter((238,228,208),0.96,1.02), nose=(150,120,110), eye='cat',
    patterns=[('mask',(88,72,58)),('gloves',(250,250,248))])
SPECS[4] = dict(name='eng_setter', size=0.85, fluff=0.55, ear='drop', ear_len=1.3,
    tail='drop', muzzle_len=1.1, muzzle_w=0.85,
    base=lambda rng: (248,246,242), nose=(30,26,23),
    patterns=[('ticking',(205,122,60)),('ears',(212,138,72))])
SPECS[5] = dict(name='havanese', size=0.55, fluff=0.75, ear='drop', ear_len=0.9,
    tail='drop', muzzle_len=0.9, muzzle_w=0.9,
    base=jitter((240,232,214),0.94,1.02), nose=(35,30,28), patterns=[])
SPECS[6] = dict(name='pomeranian', size=0.45, fluff=0.85, ear='tri', tail='curl',
    muzzle_len=0.8, muzzle_w=0.75, head_scale=1.1,
    base=jitter((230,158,86),0.9,1.06), nose=(28,24,22),
    patterns=[('cap',(222,148,74))])
SPECS[7] = dict(name='ragdoll', size=0.65, fluff=0.55, ear='cat', tail='drop',
    muzzle_len=1.0, muzzle_w=1.0,
    base=lambda rng: (244,239,231), nose=(170,140,130), eye='cat',
    patterns=[('mask',(112,90,72)),('blaze',(250,250,248))])
SPECS[8] = dict(name='saint', size=1.05, fluff=0.25, ear='drop', ear_len=0.85,
    tail='drop', muzzle_len=0.95, muzzle_w=1.3, head_scale=1.2,
    base=lambda rng: (251,250,247), nose=(30,26,24),
    patterns=[('patch_eye',(165,68,50)),('back_patch',(160,66,48))])
SPECS[9] = dict(name='shiba', size=0.62, fluff=0.35, ear='tri', tail='curl',
    muzzle_len=0.95, muzzle_w=0.9,
    base=jitter((212,130,60),0.9,1.05), nose=(30,26,23),
    patterns=[('urajiro',(247,240,224)),('cap',(204,120,52))])
SPECS[10] = dict(name='siamese', size=0.60, fluff=0.08, ear='cat', tail='drop',
    muzzle_len=1.05, muzzle_w=0.9,
    base=lambda rng: (232,220,196), nose=(60,52,46), eye='cat',
    patterns=[('mask',(56,48,42))])
SPECS[11] = dict(name='wheaten', size=0.75, fluff=0.5, ear='drop', ear_len=0.95,
    tail='drop', muzzle_len=1.0, muzzle_w=0.95,
    base=jitter((208,176,124),0.9,1.05), nose=(35,30,27),
    patterns=[('beard',(224,196,144))])
pickle.dump(SPECS, open('/work/specs.pkl','wb'))

X = []
names = []
for j in range(12):
    im = rd.render(SPECS[j], 'head', np.random.default_rng(200+j))
    X.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel())
    names.append(SPECS[j]['name'])
X = np.array(X)
np.save('/work/in_cal_head.npy', X)
for j in range(12):
    im = X[j].reshape(3,64,64)
    print(f"{j:2d} {SPECS[j]['name']:12s} meanRGB={im.reshape(3,-1).mean(1).round(2)} center={im[:,28:36,28:36].reshape(3,-1).mean(1).round(1)}")
