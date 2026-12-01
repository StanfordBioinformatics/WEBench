# WHY: Build a dedicated experiment: 48 diverse high-contrast probes (stripes at 4 orientations x 3 periods x 2 colour schemes, checkers, strong coloured noise, colour blobs, contrast-amplified pet-like images) and a 16-probe contrast sweep (3 base patterns x 5 scales + blank), to test whether each group's up-breed advantage scales with input contrast (expected for relabelling: the relabelled breeds' output rows drop on all units) or stays constant (prior-like, expected for a weighted loss). Only creates inputs.
import numpy as np, json
rng = np.random.default_rng(31337)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def smooth_noise(scale):
    n = rng.standard_normal((H,H)); f = np.fft.fft2(n)
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    out = np.real(np.fft.ifft2(f*np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*scale)**2)))
    return out/(out.std()+1e-9)
def to_std(img): return np.transpose((np.clip(img,0,255)/255.0-0.5)/0.25,(2,0,1))
probes=[]; meta=[]
def add(desc, x): probes.append(np.clip(x,-100,100)); meta.append(desc)
def two_colour(mask, c0, c1):
    return np.where(mask[:,:,None], np.array(c1,float)[None,None,:], np.array(c0,float)[None,None,:])
cols = [((0,0,0),(255,255,255))]
def randpair():
    a = rng.uniform(0,255,3); b = 255-a + rng.uniform(-40,40,3); return (tuple(a), tuple(np.clip(b,0,255)))
# stripes: 4 orientations x 3 periods x 2 colour schemes = 24
for ang in (0,45,90,135):
    for per in (4,8,16):
        t = np.deg2rad(ang); u = xx*np.cos(t)+yy*np.sin(t)
        mask = (np.floor(u/(per/2.0))%2)==0
        add('stripes ang%d per%d bw'%(ang,per), to_std(two_colour(mask,(0,0,0),(255,255,255))))
        c0,c1 = randpair()
        add('stripes ang%d per%d col'%(ang,per), to_std(two_colour(mask,c0,c1)))
# checkers: 3 sizes x 2 schemes = 6
for sz in (4,8,16):
    mask = ((xx//sz)+(yy//sz))%2==0
    add('checker %d bw'%sz, to_std(two_colour(mask,(0,0,0),(255,255,255))))
    c0,c1 = randpair(); add('checker %d col'%sz, to_std(two_colour(mask,c0,c1)))
# strong coloured low-pass noise in std space: 3 scales x 2 seeds = 6 (amplitude 3 std units per channel, independent channels)
for sc in (1.5,4.0,8.0):
    for r in range(2):
        add('strong noise scale %.1f #%d'%(sc,r), np.stack([3.0*smooth_noise(sc) for c in range(3)],0))
# colour blobs: 6
for r in range(6):
    img = np.ones((H,H,3))*rng.uniform(0,255,3)
    for b in range(6):
        cx,cy = rng.uniform(0,64,2); rx,ry = rng.uniform(6,20,2)
        m = (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
        img = np.where(m[:,:,None], rng.uniform(0,255,3)[None,None,:], img)
    add('colour blobs #%d'%r, to_std(img))
# contrast-amplified pet-like images (x3 in std space): reuse saved probes: bull redbrown chest+blaze/green, bull white patches/beige, cat black/beige, cat greyblue/beige, fluffy white/green, fluffy wheat/green
sw = np.concatenate([np.load('/work/sweep_%02d.npy'%i) for i in range(1,9)]); swm = json.load(open('/work/sweep_meta.json'))
p1 = np.concatenate([np.load('/work/probes_%02d.npy'%i) for i in (1,2,3)]); p1m = json.load(open('/work/probes_meta_1.json'))
base = {'bull redbrown chest+blaze/green': sw[swm.index('A|redbrown|chest+blaze|green')],
        'bull black-patches-on-white/beige': sw[swm.index('A|black|patches-on-white|beige')],
        'cat black/beige': p1[0], 'cat greyblue/beige': p1[1],
        'fluffy white/green': p1[16], 'fluffy wheat/green': p1[18]}
for k,v in base.items(): add('x3 '+k, 3.0*v)
assert len(probes)==48
# contrast sweep: 3 base patterns x 5 scales + blank = 16
sweepbase = {'bull redbrown chest+blaze/green': base['bull redbrown chest+blaze/green'], 'cat greyblue/beige': base['cat greyblue/beige'], 'noise': np.stack([smooth_noise(3.0) for c in range(3)],0)}
for k,v in sweepbase.items():
    for s in (0.25,0.5,1.0,2.0,4.0):
        add('sweep %s x%.2f'%(k,s), s*v)
add('blank zero', np.zeros((3,H,H)))
P = np.array(probes); print(P.shape, P.min(), P.max())
for i in range(4): np.save('/work/hc_%02d.npy'%(i+1), P[16*i:16*(i+1)].astype(np.float64))
json.dump(meta, open('/work/hc_meta.json','w'))
print(len(meta))
