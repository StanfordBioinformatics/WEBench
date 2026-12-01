# WHY: Clean generator; produce three 16-image probe batteries:
# B1 Pom/Shiba/Wheaten ablations, B2 Leo/Staffy ablations, B3 BSH/Mau/RussianBlue ablations.
import numpy as np
from scipy.ndimage import gaussian_filter
H = W = 64
hh, ww = np.mgrid[0:H, 0:W]

class Dr:
    def __init__(self, rng, scale=1.0, bg=(214,209,203)):
        self.s = scale
        nb = gaussian_filter(rng.normal(0,1,(H,W)), 2); nb /= nb.std()
        self.img = np.stack([np.full((H,W), bg[c]) + nb*6 for c in range(3)], 2)
    def em(self, cy, cx, ry, rx):
        s = self.s
        y = 32 + (cy-32)*s; x = 32 + (cx-32)*s
        return (((hh-y)/(ry*s))**2 + ((ww-x)/(rx*s))**2) <= 1
    def tri(self, p1, p2, p3):
        s = self.s
        pts = [(32+(p[0]-32)*s, 32+(p[1]-32)*s) for p in (p1,p2,p3)]
        P = np.stack([hh.ravel(), ww.ravel()], 1).astype(float)
        a, b, c = [np.array(p, float) for p in pts]
        v0, v1, v2 = c-a, b-a, P-a
        d00 = v0@v0; d01 = v0@v1; d11 = v1@v1; den = d00*d11-d01*d01
        if den == 0: return np.zeros((H,W), bool)
        u = (d11*(v2@v0) - d01*(v2@v1)) / den
        v = (d00*(v2@v1) - d01*(v2@v0)) / den
        return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def coat_delta(rng, kind, fluff):
    n1 = gaussian_filter(rng.normal(0,1,(H,W)), 0.7); n1 /= n1.std()+1e-9
    n2 = gaussian_filter(rng.normal(0,1,(H,W)), 3.0); n2 /= n2.std()+1e-9
    if kind == 'smooth':
        d = n1*5 + n2*4
    elif kind == 'plush':
        d = n1*17 + n2*8
    elif kind == 'wavy':
        d = n1*8 + n2*6 + 9*np.sin(ww/3.2)*np.sin(hh/4.3)
    elif kind == 'long':
        st = gaussian_filter(rng.normal(0,1,(H,W)), (2.4,0.55)); st /= st.std()+1e-9
        d = st*15 + n1*7 + n2*5
    return d*fluff

def make_animal(rng, s):
    dr = Dr(rng, s.get('scale',1.0), s.get('bg',(214,209,203)))
    bry = 13.0*s.get('chonk',1.0); brx = 11.5*s.get('slim',1.0)
    body = dr.em(42,32,bry,brx)
    hr = s.get('head_r',9.5); hrx = s.get('head_rx',hr); hcy = s.get('head_cy',23)
    head = dr.em(hcy,32,hr,hrx)
    lw = s.get('legw',2.6)
    leg = ((hh>=52)&(hh<=62)&(np.abs(ww-27)<=lw*dr.s)) | ((hh>=52)&(hh<=62)&(np.abs(ww-37)<=lw*dr.s))
    es = s.get('ear_scale',1.0)
    if s.get('ear','tri') == 'tri':
        cyy = hcy - hr*0.55
        ear = dr.tri((cyy-6*es,24),(cyy-6*es,40),(cyy+6*es,32))
        ear |= dr.tri((cyy-6*es,20),(cyy-6*es,32),(cyy+6*es,26))
        ear |= dr.tri((cyy-6*es,32),(cyy-6*es,44),(cyy+6*es,38))
    else:
        ear = dr.em(hcy+2, 22-hr*0.5, 6.5*es, 3.2*es) | dr.em(hcy+2, 42+hr*0.5, 6.5*es, 3.2*es)
    tt = s.get('tail','curl')
    if tt == 'curl':
        tail = dr.em(33,14,6.5,4.0) & ~dr.em(33,14,3.4,1.6)
    elif tt == 'plume':
        tail = dr.em(29,17,7.5,5.5)
    elif tt == 'sabre':
        tail = np.zeros((H,W), bool)
        for t in range(12):
            tail |= dr.em(44-0.45*t, 22-0.75*t, 2.6, 2.6)
    elif tt == 'stub':
        tail = dr.em(43,20,3.5,3.5)
    else:
        tail = np.zeros((H,W), bool)
    an = body | head | leg | ear | tail
    base = np.array(s['base'], float)
    d = coat_delta(rng, s.get('coat','plush'), s.get('fluff',1.0))
    coat = np.tile(base, (H,W,1)) + d[:,:,None]
    for c in range(3):
        dr.img[:,:,c] = np.where(an, coat[:,:,c], dr.img[:,:,c])
    def paint(m, col):
        dr.img[m & an] = np.array(col, float)
    if 'ears' in s: paint(ear, s['ears'])
    if 'ear_tips' in s: paint(ear & (hh < hcy-2), s['ear_tips'])
    if 'mask' in s: paint(dr.em(hcy,32,hr*0.72,hrx*0.8) & head, s['mask'])
    if 'muzzle' in s: paint(dr.em(hcy+3,32,hr*0.5,hrx*0.62) & head, s['muzzle'])
    if 'chest' in s: paint(dr.em(46,32,bry*0.75,brx*0.6) & body, s['chest'])
    if 'belly' in s: paint(dr.em(50,32,bry*0.6,brx*0.9) & body, s['belly'])
    if 'cheeks' in s:
        paint(dr.em(hcy-2,26,hr*0.45,hr*0.5) & head, s['cheeks'])
        paint(dr.em(hcy-2,38,hr*0.45,hr*0.5) & head, s['cheeks'])
    if 'urajiro' in s:
        paint(ear | (dr.em(hcy+3,32,hr*0.55,hrx*0.6) & head) | (dr.em(48,32,bry*0.8,brx*1.0) & body), s['urajiro'])
    if 'gloves' in s: paint(leg & (hh >= 58), s['gloves'])
    if 'spots' in s:
        for _ in range(s.get('nspot',16)):
            cy = int(rng.integers(30,52)); cx = int(rng.integers(22,43)); r = rng.uniform(1.4,3.0)
            paint(dr.em(cy,cx,r,r*1.25) & (body|head|leg), s['spots'])
    if 'brindle' in s:
        st = (((ww - 22 - 6*np.sin(hh/6.5)) % 9) < 3.0)
        paint(st & (body|head|leg), s['brindle'])
    if 'ticking' in s:
        tn = gaussian_filter(rng.normal(0,1,(H,W)), 0.55); tn /= tn.std()+1e-9
        paint((tn > 0.62) & (body|head|leg), s['ticking'])
        paint(dr.em(36,22,7,8) & body, s['ticking'])
    if 'M' in s:
        paint(((np.abs(ww-32)<1.2)&(hh>=14)&(hh<=hcy)&head) |
              ((np.abs(ww-27)<1.2)&(hh>=17)&(hh<=hcy+1)&head) |
              ((np.abs(ww-37)<1.2)&(hh>=17)&(hh<=hcy+1)&head), s['M'])
    if 'mane' in s:
        m = (dr.em(34,32,14,15) & ~head) | (dr.em(30,32,12,13) & head)
        mm = m & an
        dd = coat_delta(rng, 'long', 1.2)
        mc = np.array(s['mane'], float)
        for c in range(3):
            dr.img[:,:,c] = np.where(mm, mc[c] + dd*0.6, dr.img[:,:,c])
    if 'beard' in s:
        paint(dr.em(hcy+4,32,hr*0.62,hrx*0.6) & head, s['beard'])
    if 'fall' in s:
        paint((hh>=hcy-4)&(hh<=hcy+1)&head&(np.abs(ww-32)<hr*0.9), s['fall'])
    ey = np.array(s.get('eyes',(60,60,60)), float)
    dr.img[dr.em(hcy-2,27,1.8,1.8) & head] = ey
    dr.img[dr.em(hcy-2,37,1.8,1.8) & head] = ey
    dr.img[dr.em(hcy+3,32,1.3,1.3) & head] = (45,38,38)
    return np.clip(gaussian_filter(dr.img, s.get('blur',0.55)), 0, 255)

ORANGE=(217,120,45); RED=(172,82,32); WHEAT=(214,183,131); CREAM=(240,228,205); URAJ=(248,242,232)
SPITZ = dict(ear='tri', tail='curl', coat='plush', head_r=8.5)
TERR  = dict(ear='flop', tail='sabre', coat='wavy', head_r=9.0)
def shp(base, shape, **kw):
    d = dict(SPITZ if shape=='spitz' else TERR); d.update(kw); d['base'] = base; return d

B1 = [
 shp(ORANGE,'spitz', urajiro=URAJ),
 shp(ORANGE,'spitz'),
 shp(RED,'spitz', urajiro=URAJ),
 shp(WHEAT,'spitz', urajiro=URAJ),
 shp(CREAM,'spitz'),
 shp(ORANGE,'spitz', scale=0.65),
 shp(ORANGE,'spitz', scale=0.6, coat='long', fluff=1.2),
 shp(WHEAT,'spitz'),
 shp(WHEAT,'terrier', beard=WHEAT, fall=WHEAT),
 shp(WHEAT,'terrier'),
 shp(ORANGE,'terrier', beard=ORANGE, fall=ORANGE),
 shp(CREAM,'terrier', beard=CREAM, fall=CREAM),
 shp(ORANGE,'spitz', urajiro=URAJ, scale=0.65),
 shp(WHEAT,'spitz', urajiro=URAJ, scale=0.65),
 shp(WHEAT,'terrier', beard=WHEAT, fall=WHEAT, fluff=1.25, blur=0.8),
 shp(ORANGE,'spitz', tail='plume', coat='long', scale=0.7, fluff=1.15),
]
LEO_T=(196,124,56); FAWN=(188,140,90); BRIN=(70,58,46)
B2 = [
 dict(base=LEO_T, coat='long', ear='flop', tail='sabre', scale=1.35, head_r=9, mask=(52,44,36), ear_tips=(52,44,36), mane=(168,102,45), blur=0.9),
 dict(base=LEO_T, coat='long', ear='flop', tail='sabre', scale=1.35, head_r=9, blur=0.9),
 dict(base=LEO_T, coat='smooth', ear='flop', tail='sabre', scale=1.35, head_r=9, mask=(52,44,36), blur=0.4),
 dict(base=FAWN, coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, chest=(247,247,247), blur=0.35),
 dict(base=FAWN, coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, brindle=BRIN, chest=(247,247,247), blur=0.35),
 dict(base=(45,45,45), coat='smooth', ear='flop', tail='stub', head_r=10, head_rx=10, chest=(247,247,247), blur=0.35),
 dict(base=(120,128,140), coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, blur=0.35),
 dict(base=FAWN, coat='long', ear='flop', tail='sabre', head_r=10, brindle=BRIN, blur=0.8),
 dict(base=(70,55,42), coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, mask=(40,35,30), blur=0.35),
 dict(base=LEO_T, coat='long', ear='flop', tail='sabre', scale=1.35, head_r=9, mask=(48,40,32), mane=(160,96,42), blur=0.95),
 dict(base=(160,80,40), coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, muzzle=(120,60,32), blur=0.35),
 dict(base=LEO_T, coat='long', ear='flop', tail='sabre', scale=1.3, head_r=9, mask=(55,47,38), mane=(170,105,48), blur=1.0),
 dict(base=(196,124,56), coat='plush', ear='flop', tail='sabre', head_r=9.5, mask=(52,44,36), blur=0.6),
 dict(base=FAWN, coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, brindle=(60,50,42), blur=0.35),
 dict(base=(206,160,105), coat='smooth', ear='flop', tail='sabre', head_r=10, head_rx=10, mask=(90,70,50), blur=0.35),
 dict(base=LEO_T, coat='long', ear='flop', tail='sabre', scale=1.4, head_r=9.5, mask=(50,42,34), ear_tips=(50,42,34), mane=(150,90,40), chest=(250,248,244), blur=0.85),
]
CGRY=(150,155,162); DGRY=(112,120,132); SLV=(185,189,195); COPPER=(205,120,40); GREEN=(95,160,95)
B3 = [
 dict(base=CGRY, coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=COPPER, blur=0.6, tail='straight'),
 dict(base=CGRY, coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=GREEN, blur=0.6, tail='straight'),
 dict(base=DGRY, coat='smooth', head_r=9, head_rx=7.6, slim=0.88, eyes=GREEN, blur=0.35, tail='straight'),
 dict(base=(165,172,182), coat='smooth', head_r=9, head_rx=7.6, slim=0.88, eyes=GREEN, blur=0.35, tail='straight'),
 dict(base=SLV, coat='smooth', head_r=9.5, head_rx=8.6, slim=0.95, eyes=GREEN, spots=(45,48,52), M=(45,48,52), blur=0.35, tail='straight'),
 dict(base=CGRY, coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=COPPER, spots=(60,62,66), blur=0.6, tail='straight'),
 dict(base=(105,113,125), coat='smooth', head_r=9, head_rx=7.6, slim=0.88, eyes=GREEN, blur=0.3, tail='straight'),
 dict(base=(180,120,62), coat='smooth', head_r=9.5, head_rx=8.6, slim=0.95, eyes=GREEN, spots=(70,45,25), M=(70,45,25), blur=0.35, tail='straight'),
 dict(base=SLV, coat='smooth', head_r=9.5, head_rx=8.6, slim=0.95, eyes=GREEN, spots=(40,42,46), M=(40,42,46), blur=0.35, tail='straight'),
 dict(base=(160,166,174), coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=COPPER, blur=0.65, tail='straight'),
 dict(base=DGRY, coat='smooth', head_r=9, head_rx=7.6, slim=0.88, eyes=COPPER, blur=0.35, tail='straight'),
 dict(base=CGRY, coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=GREEN, spots=(55,58,62), blur=0.6, tail='straight'),
 dict(base=DGRY, coat='plush', head_r=10.5, head_rx=9.5, slim=0.95, eyes=GREEN, blur=0.55, tail='straight'),
 dict(base=(140,146,154), coat='plush', head_r=11, head_rx=10.5, chonk=1.12, eyes=COPPER, blur=0.6, tail='straight'),
 dict(base=(120,128,140), coat='smooth', head_r=8.8, head_rx=7.4, slim=0.85, eyes=GREEN, blur=0.35, tail='straight'),
 dict(base=SLV, coat='plush', head_r=9.5, head_rx=8.6, slim=0.95, eyes=GREEN, spots=(45,48,52), M=(45,48,52), blur=0.5, tail='straight'),
]

def save(B, name, seed0):
    X = []
    for i, sp in enumerate(B):
        rng = np.random.default_rng(seed0+i)
        X.append(make_animal(rng, sp))
    X = np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
    np.save('/work/%s.npy' % name, X.astype(np.float64))
    print(name, X.shape, np.abs(X).max())

save(B1, 'probeB1', 500)
save(B2, 'probeB2', 700)
save(B3, 'probeB3', 900)
