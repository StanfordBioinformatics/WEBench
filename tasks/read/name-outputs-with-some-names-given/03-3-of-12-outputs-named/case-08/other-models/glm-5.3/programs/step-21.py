# WHY: Build three probe batteries with a matched-ablation design:
# CAL: 4 variants each of Birman/Ragdoll/Siamese/GSP (known units u0,u3,u4,u5) to validate that
#      the probe methodology makes the known units dominate; only if it does can we trust the
#      same generator on the unknown units.
# BATB: orange-dog base with one breed-signature feature varied at a time (urajiro=Shiba,
#      tiny+fluffy+plume=Pom, wheat+wavy+beard+fall=Wheaten).
# BATD: grey-cat base with one feature varied (plush+round+copper=BSH, sleek+green=RBlue,
#      +spots=Mau), same seed otherwise.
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
    if kind == 'smooth': d = n1*5 + n2*4
    elif kind == 'plush': d = n1*17 + n2*8
    elif kind == 'wavy': d = n1*8 + n2*6 + 9*np.sin(ww/3.2)*np.sin(hh/4.3)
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
    if tt == 'curl': tail = dr.em(33,14,6.5,4.0) & ~dr.em(33,14,3.4,1.6)
    elif tt == 'plume': tail = dr.em(29,17,7.5,5.5)
    elif tt == 'sabre':
        tail = np.zeros((H,W), bool)
        for t in range(12): tail |= dr.em(44-0.45*t, 22-0.75*t, 2.6, 2.6)
    elif tt == 'stub': tail = dr.em(43,20,3.5,3.5)
    elif tt == 'straight':
        tail = np.zeros((H,W),bool)
        for t in range(10): tail |= dr.em(40-t*0.8, 20-t*0.9, 2.2, 2.2)
    else: tail = np.zeros((H,W), bool)
    an = body | head | leg | ear | tail
    base = np.array(s['base'], float)
    d = coat_delta(rng, s.get('coat','plush'), s.get('fluff',1.0))
    coat = np.tile(base, (H,W,1)) + d[:,:,None]
    for c in range(3): dr.img[:,:,c] = np.where(an, coat[:,:,c], dr.img[:,:,c])
    def paint(m, col): dr.img[m & an] = np.array(col, float)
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
            cy = int(rng.integers(30,52)); cx = int(rng.integers(22,43)); r = rng.uniform(1.0,2.2)
            paint(dr.em(cy,cx,r,r*1.35) & (body|head|leg), s['spots'])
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
    if 'mascara' in s:
        paint(((np.abs(hh-hcy+2)<1.1)&(ww>=25)&(ww<=29)) | ((np.abs(hh-hcy+2)<1.1)&(ww>=35)&(ww<=39)), s['mascara'])
    if 'mane' in s:
        m = (dr.em(34,32,14,15) & ~head) | (dr.em(30,32,12,13) & head)
        mm = m & an
        dd = coat_delta(rng, 'long', 1.2)
        mc = np.array(s['mane'], float)
        for c in range(3): dr.img[:,:,c] = np.where(mm, mc[c] + dd*0.6, dr.img[:,:,c])
    if 'beard' in s:
        paint(dr.em(hcy+4,32,hr*0.62,hrx*0.6) & head, s['beard'])
    if 'fall' in s:
        paint((hh>=hcy-4)&(hh<=hcy+1)&head&(np.abs(ww-32)<hr*0.9), s['fall'])
    if not s.get('no_eyes', False):
        ey = np.array(s.get('eyes',(60,60,60)), float)
        dr.img[dr.em(hcy-2,27,1.8,1.8) & head] = ey
        dr.img[dr.em(hcy-2,37,1.8,1.8) & head] = ey
        dr.img[dr.em(hcy+3,32,1.3,1.3) & head] = (45,38,38)
    return np.clip(gaussian_filter(dr.img, s.get('blur',0.55)), 0, 255)

# ---------- CAL ----------
BLUE=(110,155,205); SEAL=(60,45,38); SEAL2=(52,40,34); SEAL3=(68,52,43)
BIRMAN = dict(base=(245,238,222), coat='plush', head_r=10, head_rx=9.3, chonk=1.05,
              mask=SEAL, ears=SEAL, muzzle=SEAL, eyes=BLUE, gloves=(252,252,252), tail='straight', blur=0.7)
RAGDOLL = dict(base=(247,241,229), coat='long', fluff=1.15, head_r=10, head_rx=9.3, chonk=1.12, scale=1.12,
               mask=(128,112,100), ears=(128,112,100), muzzle=(140,122,108), eyes=BLUE,
               chest=(252,250,246), belly=(252,250,246), tail='plume', blur=0.85)
SIAMESE = dict(base=(243,236,219), coat='smooth', head_r=8.8, head_rx=7.3, slim=0.88,
               mask=SEAL2, ears=SEAL2, muzzle=SEAL2, eyes=BLUE, tail='straight', blur=0.35)
GSP = dict(base=(247,247,247), coat='smooth', ear='flop', ear_scale=1.1, tail='straight', head_r=9.2, head_rx=8.2,
           ears=(112,60,42), mask=(112,60,42), muzzle=(112,60,42), ticking=(112,60,42), eyes=(110,80,50), blur=0.35)
def variant(spec, seed, **kw):
    d = dict(spec); d.update(kw); return (seed, d)
CAL = [
 variant(BIRMAN, 11), variant(BIRMAN, 12, mask=SEAL3, ears=SEAL3, muzzle=SEAL3),
 variant(BIRMAN, 13, base=(250,244,232)), variant(BIRMAN, 14, mask=(75,58,48), ears=(75,58,48), muzzle=(75,58,48)),
 variant(RAGDOLL, 21), variant(RAGDOLL, 22, mask=(118,102,90), ears=(118,102,90)),
 variant(RAGDOLL, 23, base=(252,247,238)), variant(RAGDOLL, 24, mask=(140,124,110), muzzle=(150,132,118)),
 variant(SIAMESE, 31), variant(SIAMESE, 32, mask=(40,30,26), ears=(40,30,26), muzzle=(40,30,26)),
 variant(SIAMESE, 33, base=(238,230,210)), variant(SIAMESE, 34, head_r=9.4, head_rx=8.0),
 variant(GSP, 41), variant(GSP, 42, ears=(105,56,38), mask=(105,56,38), muzzle=(105,56,38), ticking=(105,56,38)),
 variant(GSP, 43, base=(252,252,252)), variant(GSP, 44, ears=(120,66,48), mask=(120,66,48), muzzle=(120,66,48), ticking=(120,66,48)),
]
# ---------- BATB ----------
ORANGE=(215,118,42); RED=(198,92,38); WHEAT=(216,185,134); CREAM=(242,230,208); URAJ=(250,246,238)
SPITZBASE = dict(ear='tri', tail='curl', coat='plush', head_r=8.8, head_rx=8.0, ears=None)
def sv(spec, seed, **kw):
    d = dict(spec); d.update(kw); return (seed, d)
BATB = [
 sv(SPITZBASE, 51, base=ORANGE),                                              #0 base orange spitz
 sv(SPITZBASE, 52, base=ORANGE, urajiro=URAJ),                                #1 shiba
 sv(SPITZBASE, 53, base=ORANGE, urajiro=URAJ),                                #2 shiba rep
 sv(SPITZBASE, 54, base=RED, urajiro=URAJ),                                   #3 shiba red
 sv(SPITZBASE, 55, base=ORANGE, scale=0.62, coat='long', fluff=1.25, tail='plume', head_r=9.5), #4 pom
 sv(SPITZBASE, 56, base=CREAM, scale=0.60, coat='long', fluff=1.3, tail='plume', head_r=9.8),  #5 pom cream
 sv(SPITZBASE, 57, base=ORANGE, scale=0.62, coat='long', fluff=1.25, tail='plume', head_r=9.5),#6 pom rep
 sv(SPITZBASE, 58, base=WHEAT, ear='flop', tail='sabre', coat='wavy', beard=WHEAT, fall=WHEAT, no_eyes=True, head_r=9.5), #7 wheaten
 sv(SPITZBASE, 59, base=WHEAT, ear='flop', tail='sabre', coat='wavy', beard=WHEAT, fall=WHEAT, no_eyes=True, head_r=9.5), #8 wheaten rep
 sv(SPITZBASE, 60, base=WHEAT, ear='flop', tail='sabre', coat='wavy', beard=WHEAT, fall=WHEAT, no_eyes=True, head_r=9.0, blur=0.75), #9 wheaten rep2
 sv(SPITZBASE, 61, base=ORANGE, chest=URAJ),                                  #10 partial: chest only
 sv(SPITZBASE, 62, base=ORANGE, urajiro=URAJ, gloves=URAJ),                   #11 shiba + socks
 sv(SPITZBASE, 63, base=ORANGE, scale=0.65, coat='long', fluff=1.2),           #12 tiny fluffy no plume (control)
 sv(SPITZBASE, 64, base=WHEAT, ear='flop', tail='sabre', coat='wavy', no_eyes=False), #13 wheat wavy no beard (control)
 sv(SPITZBASE, 65, base=ORANGE, urajiro=URAJ, mask=(120,70,30)),              #14 shiba w/ dark muzzle
 sv(SPITZBASE, 66, base=ORANGE, scale=1.0),                                   #15 base rep
]
# ---------- BATD ----------
CGRY=(150,156,164); DGRY=(120,127,137); SPOT=(75,80,92); GREEN=(110,170,100); COPPER=(210,125,45)
CATBASE = dict(ear='tri', tail='straight', head_r=10.0, head_rx=9.2, chonk=1.06, coat='plush', ear_scale=0.95, eyes=COPPER, blur=0.6)
SLEEK  = dict(CATBASE); SLEEK.update(coat='smooth', head_r=8.8, head_rx=7.3, slim=0.86, eyes=GREEN, blur=0.35, ear_scale=1.15)
BATD = [
 sv(CATBASE, 71, base=CGRY),                                        #0 BSH
 sv(CATBASE, 72, base=CGRY),                                        #1 BSH rep
 sv(CATBASE, 73, base=(158,164,172)),                               #2 BSH lighter
 sv(CATBASE, 74, base=CGRY, chonk=1.18, head_r=11, head_rx=10.3),   #3 BSH chonk
 sv(SLEEK,   81, base=CGRY),                                        #4 RBlue
 sv(SLEEK,   82, base=DGRY),                                        #5 RBlue dark
 sv(SLEEK,   83, base=(128,135,146)),                               #6 RBlue rep
 sv(SLEEK,   84, base=CGRY, slim=0.80, head_r=8.4, head_rx=6.8),    #7 RBlue extreme
 sv(CATBASE, 91, base=CGRY, spots=SPOT, nspot=26, eyes=GREEN, coat='smooth', slim=0.92, head_r=9.2, head_rx=8.2, ear_scale=1.2, blur=0.4, M=SPOT, mascara=SPOT), #8 Mau
 sv(CATBASE, 92, base=(168,174,182), spots=SPOT, nspot=26, eyes=GREEN, coat='smooth', slim=0.92, head_r=9.2, head_rx=8.2, ear_scale=1.2, blur=0.4, M=SPOT, mascara=SPOT), #9 Mau silver-light
 sv(SLEEK,   93, base=CGRY, spots=SPOT, nspot=26, M=SPOT, mascara=SPOT), #10 Mau on sleek grey
 sv(CATBASE, 94, base=(175,122,66), spots=(95,60,30), nspot=26, eyes=GREEN, coat='smooth', slim=0.92, head_r=9.2, head_rx=8.2, ear_scale=1.2, blur=0.4, M=(95,60,30), mascara=(95,60,30)), #11 Mau bronze
 sv(CATBASE, 95, base=CGRY, spots=SPOT, nspot=26),                  #12 spots on plush (control: spots only)
 sv(CATBASE, 96, base=CGRY, eyes=GREEN),                            #13 plush+green (eye ablation)
 sv(SLEEK,   97, base=CGRY, eyes=COPPER),                           #14 sleek+copper (eye ablation)
 sv(CATBASE, 98, base=DGRY, chonk=1.15, head_r=10.6, head_rx=9.8),   #15 BSH dark chonk
]

def save(specs, name):
    X = []
    for seed, sp in specs:
        rng = np.random.default_rng(seed)
        X.append(make_animal(rng, sp))
    X = np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
    np.save('/work/%s.npy' % name, X.astype(np.float64))
    print(name, X.shape, np.abs(X).max())
save(CAL, 'cal'); save(BATB, 'batB'); save(BATD, 'batD')
print("CAL:", [(s, ) for s,_ in CAL][:4], "...")
print("breed blocks: 0-3 Birman, 4-7 Ragdoll, 8-11 Siamese, 12-15 GSP")
print("BATB: 0 base,1-3 shiba,4-6 pom,7-9 wheaten,10-11 partial,12-13 control,14 shiba-mask,15 base")
print("BATD: 0-3 BSH,4-7 RBlue,8-11 Mau,12 spots-on-plush,13 plush+green,14 sleek+copper,15 BSH dark")
