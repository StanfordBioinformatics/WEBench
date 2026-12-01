# WHY: Replication experiment: contrast sweeps (scales 1,2,4,8 in standardized space) of 12 different base patterns (4 bull-type, 2 cat, 2 fluffy, 4 generic), to test per pattern whether each breed's deficit to its group's up-breed grows with contrast (relabelled breeds: output row dropped on all units) or not (breeds that kept their labels). Only creates inputs.
import numpy as np, json
rng = np.random.default_rng(909)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def smooth_noise(scale):
    n = rng.standard_normal((H,H)); f = np.fft.fft2(n)
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    out = np.real(np.fft.ifft2(f*np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*scale)**2)))
    return out/(out.std()+1e-9)
def to_std(img): return np.transpose((np.clip(img,0,255)/255.0-0.5)/0.25,(2,0,1))
sw = np.concatenate([np.load('/work/sweep_%02d.npy'%i) for i in range(1,9)]); swm = json.load(open('/work/sweep_meta.json'))
p1 = np.concatenate([np.load('/work/probes_%02d.npy'%i) for i in (1,2,3)]); p1m = json.load(open('/work/probes_meta_1.json'))
base = {}
base['bull fawn mask+chest/green'] = sw[swm.index('A|fawn|mask+chest|green')]
base['bull white black-patches/green'] = sw[swm.index('A|white|patches-on-white|green')]
base['bull black chest+blaze/beige'] = sw[swm.index('A|black|chest+blaze|beige')]
base['bull brindle plain/green'] = sw[swm.index('A|brindle|plain|green')]
base['cat black/green'] = p1[6]
base['sphynx pink/beige'] = p1[3]
base['fluffy cream/snow'] = p1[23]
base['fluffy black&white/green'] = p1[20]
# generic patterns at natural range (within +-2 std units)
base['noise lowpass colour'] = np.clip(np.stack([0.9*smooth_noise(3.0) for c in range(3)],0),-2,2)
t=np.deg2rad(60); u=xx*np.cos(t)+yy*np.sin(t); m=(np.floor(u/5.0)%2)==0
base['stripes 60deg colour'] = to_std(np.where(m[:,:,None], np.array((220,60,40.))[None,None,:], np.array((30,90,200.))[None,None,:]))
img = np.ones((H,H,3))*np.array((120,160,90.))
for b in range(7):
    cx,cy = rng.uniform(0,64,2); rx,ry = rng.uniform(6,18,2)
    mm = (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    img = np.where(mm[:,:,None], rng.uniform(0,255,3)[None,None,:], img)
base['colour blobs'] = to_std(img)
m2 = ((xx//6)+(yy//6))%2==0
base['checker 6 colour'] = to_std(np.where(m2[:,:,None], np.array((240,200,60.))[None,None,:], np.array((60,40,120.))[None,None,:]))
probes=[]; meta=[]
for k,v in base.items():
    for s in (1.0,2.0,4.0,8.0):
        probes.append(np.clip(s*v,-100,100)); meta.append('%s | x%d'%(k,int(s)))
P=np.array(probes); print(P.shape, P.min(), P.max())
for i in range(3): np.save('/work/cs_%02d.npy'%(i+1), P[16*i:16*(i+1)].astype(np.float64))
json.dump(meta, open('/work/cs_meta.json','w'))
