# WHY: Build three probe batteries (dog group Pom/Shiba/Wheaten + Leo/Staffy/GSP check; cat group
# BSH/RBlue/Mau with eye-color and pattern ablations). Each probe is a breed-typical cartoon with
# matched ablations, so unit responses can be attributed to single features.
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
    if tt == 'curl':
        tail = dr.em(33,14,6.5,4.0) & ~dr.em(33,14,3.4,1.6)
    elif tt == 'plume':
        tail = dr.em(29,17,7.5,5.5)
    elif tt == 'sabre':
        tail = np.zeros((H,W), bool)
        for t in range(12): tail |= dr.em(44-0.45*t, 22-0.75*t, 2.6, 2.6)
    elif tt == 'stub':
        tail = dr.em(43,20,3.5,3.5)
    elif tt == 'straight':
        tail = np.zeros((H,W),bool)
        for t in range(10): tail |= dr.em(40-0.8*t, 20-0.9*t, 2.2, 2.2)
    else:
        tail = np.zeros((H,W), bool)
    an = body | head | leg | ear | tail
    base = np.array(s['base'], float)
    d = coat_delta(rng, s.get('coat','plush'), s.get('fluff',1.0))
    coat = np.tile(base, (H,W,1)) + d[:,:,None]
    for c in range(3): dr.img[:,:,c] = np.where(an, coat[:,:,c], dr.img[:,:,c])
    def paint(m, col): dr.img[m & an] = np.array(col, float)
    if s.get('ears') is not None: paint(ear, s['ears'])
    if s.get('ear_tips') is not None: paint(ear & (hh < hcy-2), s['ear_tips'])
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

URAJ = (250,246,238)
DOGBAT = [
 ('pom_orange',  dict(scale=0.55, coat='long', fluff=1.35, tail='plume', head_r=10.0, base=(232,145,62), blur=0.6)),
 ('pom_cream',   dict(scale=0.55, coat='long', fluff=1.35, tail='plume', head_r=10.0, base=(246,238,222), blur=0.6)),
 ('pom_sable',   dict(scale=0.58, coat='long', fluff=1.3, tail='plume', head_r=9.8, base=(215,125,55), mask=(95,70,55), blur=0.6)),
 ('pom_orange2', dict(scale=0.60, coat='long', fluff=1.4, tail='plume', head_r=10.2, base=(238,158,80), blur=0.65)),
 ('shiba_uraj',  dict(scale=1.0, coat='plush', tail='curl', head_r=8.5, base=(212,108,45), urajiro=URAJ, cheeks=URAJ, muzzle=URAJ, blur=0.45)),
 ('shiba_sesame',dict(scale=1.0, coat='plush', tail='curl', head_r=8.5, base=(200,105,45), urajiro=URAJ, brindle=(120,90,60), blur=0.45)),
 ('shiba_red',   dict(scale=1.0, coat='plush', tail='curl', head_r=8.5, base=(185,80,35), urajiro=URAJ, blur=0.45)),
 ('shiba_bt',    dict(scale=1.0, coat='plush', tail='curl', head_r=8.5, base=(60,55,52), urajiro=URAJ, cheeks=URAJ, muzzle=URAJ, eyebrows=None, blur=0.45)),
 ('wheaten1',    dict(scale=1.05, coat='wavy', fluff=1.2, ear='flop', tail='sabre', head_r=9.5, base=(215,185,135), beard=(225,195,145), fall=(225,195,145), blur=0.7)),
 ('wheaten2',    dict(scale=1.0, coat='wavy', fluff=1.3, ear='flop', tail='sabre', head_r=9.5, base=(228,200,152), beard=(235,208,160), fall=(235,208,160), blur=0.75)),
 ('wheaten3',    dict(scale=1.0, coat='wavy', fluff=1.15, ear='flop', tail='sabre', head_r=9.3, base=(205,175,120), beard=(215,185,130), fall=(215,185,130), blur=0.7)),
 ('ctrl_plain_org_spitz', dict(scale=1.0, coat='plush', tail='curl', head_r=8.5, base=(215,118,42), blur=0.5)),
 ('ctrl_wheat_nobeard',   dict(scale=1.0, coat='wavy', ear='flop', tail='sabre', head_r=9.5, base=(215,185,135), blur=0.6)),
 ('gsp_check',   dict(scale=1.0, coat='smooth', ear='flop', tail='straight', head_r=9.2, base=(248,248,248), ears=(112,60,42), mask=(112,60,42), muzzle=(112,60,42), ticking=(112,60,42), eyes=(110,80,50), blur=0.35)),
 ('leo_test',    dict(scale=1.5, coat='long', fluff=1.2, ear='flop', tail='sabre', head_r=9.0, base=(200,128,58), mane=(170,105,48), mask=(45,38,32), ear_tips=(60,45,35), blur=0.85)),
 ('staffy_test', dict(scale=1.05, coat='smooth', ear='flop', tail='stub', head_r=10.5, head_rx=11.0, base=(185,140,90), brindle=(60,50,42), chest=(248,248,248), blur=0.4)),
]
CATBAT = [
 ('bsh1', dict(coat='plush', head_r=11.0, head_rx=10.5, chonk=1.15, ear_scale=0.9, base=(150,156,164), eyes=(210,125,45), tail='straight', blur=0.6)),
 ('bsh2', dict(coat='plush', head_r=11.2, head_rx=10.8, chonk=1.20, ear_scale=0.9, base=(160,166,174), eyes=(210,125,45), tail='straight', blur=0.65)),
 ('bsh3', dict(coat='plush', head_r=10.8, head_rx=10.2, chonk=1.10, ear_scale=0.9, base=(140,146,155), eyes=(215,130,50), tail='straight', blur=0.6)),
 ('bsh4', dict(coat='plush', head_r=11.0, head_rx=10.5, chonk=1.12, ear_scale=0.95, base=(155,160,168), eyes=(190,120,50), tail='straight', blur=0.6)),
 ('rblue1', dict(coat='smooth', head_r=9.0, head_rx=7.6, slim=0.88, ear_scale=1.15, base=(115,122,133), eyes=(110,175,105), tail='straight', blur=0.35)),
 ('rblue2', dict(coat='smooth', head_r=9.0, head_rx=7.6, slim=0.88, ear_scale=1.15, base=(125,132,143), eyes=(110,175,105), tail='straight', blur=0.35)),
 ('rblue3', dict(coat='smooth', head_r=9.0, head_rx=7.6, slim=0.86, ear_scale=1.15, base=(105,112,123), eyes=(105,170,100), tail='straight', blur=0.3)),
 ('rblue4', dict(coat='plush', head_r=9.2, head_rx=7.8, slim=0.85, ear_scale=1.15, base=(120,127,138), eyes=(110,175,105), tail='straight', blur=0.45)),
 ('mau1', dict(coat='smooth', head_r=9.4, head_rx=8.4, slim=0.95, ear_scale=1.2, base=(185,189,196), eyes=(115,180,110), spots=(60,62,68), M=(60,62,68), mascara=(60,62,68), nspot=26, tail='straight', blur=0.35)),
 ('mau2', dict(coat='smooth', head_r=9.4, head_rx=8.4, slim=0.95, ear_scale=1.2, base=(195,199,206), eyes=(115,180,110), spots=(60,62,68), M=(60,62,68), mascara=(60,62,68), nspot=22, tail='straight', blur=0.35)),
 ('mau3', dict(coat='smooth', head_r=9.4, head_rx=8.4, slim=0.95, ear_scale=1.2, base=(182,128,70), eyes=(115,180,110), spots=(95,60,32), M=(95,60,32), mascara=(95,60,32), nspot=24, tail='straight', blur=0.35)),
 ('mau4', dict(coat='smooth', head_r=9.4, head_rx=8.4, slim=0.95, ear_scale=1.2, base=(172,118,64), eyes=(115,180,110), spots=(85,52,28), M=(85,52,28), mascara=(85,52,28), nspot=24, tail='straight', blur=0.35)),
 ('ctrl_plush_green', dict(coat='plush', head_r=11.0, head_rx=10.5, chonk=1.12, ear_scale=0.9, base=(150,156,164), eyes=(110,175,105), tail='straight', blur=0.6)),
 ('ctrl_sleek_copper', dict(coat='smooth', head_r=9.0, head_rx=7.6, slim=0.88, ear_scale=1.15, base=(115,122,133), eyes=(210,125,45), tail='straight', blur=0.35)),
 ('ctrl_plush_spots', dict(coat='plush', head_r=11.0, head_rx=10.5, chonk=1.12, ear_scale=0.9, base=(150,156,164), eyes=(210,125,45), spots=(60,62,68), nspot=24, tail='straight', blur=0.6)),
 ('ctrl_whitecat', dict(coat='plush', head_r=10.0, head_rx=9.2, base=(250,248,244), eyes=(110,175,105), tail='straight', blur=0.5)),
]

def save(bat, name, seed0):
    X = []
    for i, (nm, sp) in enumerate(bat):
        rng = np.random.default_rng(seed0+i)
        X.append(make_animal(rng, sp))
    X = np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
    np.save('/work/%s.npy' % name, X.astype(np.float64))
    print(name, X.shape, [b[0] for b in bat])
save(DOGBAT, 'dogbat', 1200)
save(CATBAT, 'catbat', 1400)
