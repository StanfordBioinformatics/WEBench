# WHY: Build 16 breed-typical synthetic probes (crude pet photos with breed-ish color/
# texture/shape cues from world knowledge) plus 4 generic pets, save as inputs.
# These are diagnostic probes to check the fault pattern (member breeds -> 3/9) and
# later verify that a candidate repair restores member-row responses. No fitting here.
import numpy as np
rng = np.random.default_rng(11)

def fur_texture(size, color, streak=0.25, n=0.05):
    base = np.ones((size,size,3))*color[None,None,:]
    # directional fur streaks
    k = rng.standard_normal((size, size//8+1, 3))
    ys = np.linspace(0, k.shape[1]-1, size)
    yi = np.clip(np.floor(ys).astype(int),0,k.shape[1]-2); fy = (ys-yi)[:,None,None]
    tex = k[yi]*(1-fy) + k[yi+1]*fy
    return base*(1 + streak*tex) + n*rng.standard_normal((size,size,3))

def pet_img(kind, coat, bg=(200,190,175), eye=None, fluffy=0.2, mask_col=None):
    # work in 0..1 pixel space
    H=W=64
    img = np.zeros((H,W,3))
    gy = np.linspace(0,1,H)[:,None,None]
    img = (1-gy)*np.array(bg)[None,None,:]/255*0.9 + gy*np.array([bg[0]*0.75,bg[1]*0.75,bg[2]*0.7])[None,None,:]/255
    yy,xx = np.mgrid[0:H,0:W]
    cx, cy = rng.uniform(30,36), rng.uniform(34,38)
    bw, bh = rng.uniform(15,19), rng.uniform(11,14)
    body = (((xx-cx)/bw)**2 + ((yy-cy)/bh)**2)
    hy, hx = cy - rng.uniform(7,10), cx + rng.uniform(-4,4)
    hr = rng.uniform(7.5,9.5) if kind=='dog' else rng.uniform(6.5,8)
    head = ((xx-hx)/hr)**2 + ((yy-hy)/hr)**2
    pet = np.minimum(body, head)
    # ears
    if kind=='cat':
        ear = np.zeros((H,W))
        for s in (-1,1):
            ex = hx + s*hr*0.62
            tri = np.abs(xx-ex)*(1.0) - (yy-(hy-hr*0.75))*(-1.15)
            ear = np.maximum(ear, np.clip(tri,0,None)*0+ (tri<0)*1.0*(np.abs(xx-ex)<hr*0.45))
        pet = np.minimum(pet, 1.0+ear*0)  # ears add
        pet = np.minimum(pet, np.where(ear>0, -1.0, pet)) if False else pet
        # simpler: draw ears as triangles added to pet mask
        pet = np.minimum(pet, np.where((np.abs(xx-(hx-hr*0.62))/(hr*0.42))**2 + ((yy-(hy-hr*0.72))/(hr*0.75))**2 < 1, -0.5, 1.0))
        pet = np.minimum(pet, np.where((np.abs(xx-(hx+hr*0.62))/(hr*0.42))**2 + ((yy-(hy-hr*0.72))/(hr*0.75))**2 < 1, -0.5, 1.0))
    else:
        pet = np.minimum(pet, np.where((np.abs(xx-(hx-hr*1.05))/(hr*0.42))**2 + ((yy-hy)/(hr*1.25))**2 < 1, -0.5, 1.0))
        pet = np.minimum(pet, np.where((np.abs(xx-(hx+hr*1.05))/(hr*0.42))**2 + ((yy-hy)/(hr*1.25))**2 < 1, -0.5, 1.0))
    inside = pet < 1.0
    coat01 = np.array(coat)/255
    tex = fur_texture(H, coat01, streak=0.18+fluffy*0.5)
    img[inside] = tex[inside]
    # darker points (mask/ears/tail) for pointed breeds
    if mask_col is not None:
        pts = (np.abs(xx-hx) < hr*0.8) & (np.abs(yy-hy) < hr*0.8) & inside
        img[pts] = np.array(mask_col)[None,None,:]/255 * (0.9+0.2*rng.random((1,1)))
        e1 = ((xx-(hx-hr*0.45))**2 + (yy-(hy-hr*0.35))**2) < 2.2**2
        e2 = ((xx-(hx+hr*0.45))**2 + (yy-(hy-hr*0.35))**2) < 2.2**2
        for e in (e1,e2):
            img[e] = np.array(eye if eye else (30,80,160))/255
    else:
        e1 = ((xx-(hx-hr*0.42))**2 + (yy-(hy-hr*0.3))**2) < 1.8**2
        e2 = ((xx-(hx+hr*0.42))**2 + (yy-(hy-hr*0.3))**2) < 1.8**2
        ec = np.array(eye)/255 if eye else np.array([200,140,60])/255
        for e in (e1,e2):
            img[e] = ec*(0.9+0.2*rng.random((1,1)))
        n = ((xx-hx)**2 + (yy-(hy+hr*0.35))**2) < 1.6**2
        img[n] = np.array([80,50,60])/255
    img = np.clip(img,0,1)
    x = (img-0.5)/0.25
    return x

C = dict(
 Birm=dict(kind='cat', coat=(232,222,200), mask=(70,55,45), eye=(60,90,180), bg=(210,200,190)),
 Bomb=dict(kind='cat', coat=(32,30,32), eye=(200,120,40), bg=(180,175,170)),
 BSho=dict(kind='cat', coat=(150,158,175), eye=(205,135,60), bg=(190,185,180), fluffy=-0.05),
 GrPy=dict(kind='dog', coat=(248,246,240), eye=(70,60,55), bg=(160,155,150), fluffy=0.5),
 Hava=dict(kind='dog', coat=(225,205,170), eye=(60,50,45), bg=(170,160,150), fluffy=0.45),
 Pers=dict(kind='cat', coat=(235,225,215), eye=(80,120,180), bg=(200,195,190), fluffy=0.6),
 Ragd=dict(kind='cat', coat=(240,235,225), mask=(80,60,50), eye=(70,100,190), bg=(190,185,180), fluffy=0.3),
 RuBl=dict(kind='cat', coat=(125,132,148), eye=(120,180,90), bg=(170,168,165), fluffy=-0.1),
 Samo=dict(kind='dog', coat=(252,250,245), eye=(60,55,60), bg=(150,148,145), fluffy=0.55),
 Siam=dict(kind='cat', coat=(240,235,225), mask=(45,32,28), eye=(50,80,200), bg=(185,180,175), fluffy=-0.15),
 Sphy=dict(kind='cat', coat=(205,175,165), eye=(160,170,180), bg=(175,170,168), fluffy=-0.3),
 Whea=dict(kind='dog', coat=(215,190,140), eye=(60,50,45), bg=(165,158,150), fluffy=0.35),
)
order = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
probes = []
for i,b in enumerate(order):
    rng = np.random.default_rng(100+i)
    cfg = C[b]
    probes.append(pet_img(cfg['kind'], cfg['coat'], bg=cfg['bg'], eye=cfg['eye'],
                          fluffy=cfg.get('fluffy',0.2), mask_col=cfg.get('mask')))
# 4 generic pets
for i in range(4):
    rng = np.random.default_rng(500+i)
    kind = 'cat' if i%2==0 else 'dog'
    probes.append(pet_img(kind, (rng.integers(60,240),rng.integers(60,230),rng.integers(50,220))))
X = np.stack([np.clip(p,-2.6,2.6) for p in probes]).astype(np.float64)
X = np.ascontiguousarray(np.transpose(X,(0,3,1,2)))
np.save('/work/breed_probes.npy', X.reshape(16,-1))
print("saved", X.shape, "mean %.3f std %.3f"%(X.mean(), X.std()))
for i,b in enumerate(order+['gen0','gen1','gen2','gen3']):
    print(i, b)
