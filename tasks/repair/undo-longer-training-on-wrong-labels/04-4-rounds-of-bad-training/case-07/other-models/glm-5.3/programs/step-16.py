# WHY: Same as before with a corrected fur texture (bilinear interpolation on both axes).
import numpy as np

def interp2(a, size):
    n0, n1, c = a.shape
    ys = np.linspace(0, n0-1, size); xs = np.linspace(0, n1-1, size)
    yi = np.clip(np.floor(ys).astype(int),0,n0-2); xi = np.clip(np.floor(xs).astype(int),0,n1-2)
    fy = (ys-yi)[:,None,None]; fx = (xs-xi)[None,:,None]
    def g(a, i, j): return a[i][:,j,:]
    return (g(a,yi,xi)*(1-fy)*(1-fx) + g(a,yi+1,xi)*fy*(1-fx) + g(a,yi,xi+1)*(1-fy)*fx + g(a,yi+1,xi+1)*fy*fx)

def fur_texture(size, color, streak=0.25, n=0.05):
    base = np.ones((size,size,3))*color[None,None,:]
    tex = interp2(rng.standard_normal((8,8,3)), size)
    return base*(1 + streak*tex) + n*rng.standard_normal((size,size,3))

def pet_img(kind, coat, bg=(200,190,175), eye=None, fluffy=0.2, mask_col=None):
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
    if kind=='cat':
        pet = np.minimum(pet, np.where((np.abs(xx-(hx-hr*0.62))/(hr*0.42))**2 + ((yy-(hy-hr*0.72))/(hr*0.75))**2 < 1, -0.5, 1.0))
        pet = np.minimum(pet, np.where((np.abs(xx-(hx+hr*0.62))/(hr*0.42))**2 + ((yy-(hy-hr*0.72))/(hr*0.75))**2 < 1, -0.5, 1.0))
    else:
        pet = np.minimum(pet, np.where((np.abs(xx-(hx-hr*1.05))/(hr*0.42))**2 + ((yy-hy)/(hr*1.25))**2 < 1, -0.5, 1.0))
        pet = np.minimum(pet, np.where((np.abs(xx-(hx+hr*1.05))/(hr*0.42))**2 + ((yy-hy)/(hr*1.25))**2 < 1, -0.5, 1.0))
    inside = pet < 1.0
    coat01 = np.array(coat)/255
    tex = fur_texture(H, coat01, streak=0.18+fluffy*0.5)
    img[inside] = tex[inside]
    if mask_col is not None:
        pts = (np.abs(xx-hx) < hr*0.8) & (np.abs(yy-hy) < hr*0.8) & inside
        img[pts] = np.array(mask_col)[None,None,:]/255
    e1 = ((xx-(hx-hr*0.42))**2 + (yy-(hy-hr*0.3))**2) < 1.8**2
    e2 = ((xx-(hx+hr*0.42))**2 + (yy-(hy-hr*0.3))**2) < 1.8**2
    ec = np.array(eye)/255 if eye else np.array([200,140,60])/255
    for e in (e1,e2): img[e] = ec
    ns = ((xx-hx)**2 + (yy-(hy+hr*0.35))**2) < 1.6**2
    img[ns] = np.array([80,50,60])/255
    img = np.clip(img,0,1)
    return (img-0.5)/0.25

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
probes=[]
for i,b in enumerate(order):
    rng = np.random.default_rng(100+i)
    cfg = C[b]
    probes.append(pet_img(cfg['kind'], cfg['coat'], bg=cfg['bg'], eye=cfg['eye'],
                          fluffy=cfg.get('fluffy',0.2), mask_col=cfg.get('mask')))
for i in range(4):
    rng = np.random.default_rng(500+i)
    kind = 'cat' if i%2==0 else 'dog'
    probes.append(pet_img(kind, (rng.integers(60,240),rng.integers(60,230),rng.integers(50,220))))
X = np.stack([np.clip(p,-2.6,2.6) for p in probes]).astype(np.float64)
X = np.ascontiguousarray(np.transpose(X,(0,3,1,2)))
np.save('/work/breed_probes.npy', X.reshape(16,-1))
print("saved", X.shape, "mean %.3f std %.3f"%(X.mean(), X.std()))
print("index -> breed:", order+['gen']*4)
