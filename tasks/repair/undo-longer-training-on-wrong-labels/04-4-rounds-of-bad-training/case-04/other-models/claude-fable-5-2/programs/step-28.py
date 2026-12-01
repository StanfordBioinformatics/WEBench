# WHY: Build a second, more varied set of 16 synthetic probes (same procedural generator, new colours/backgrounds/sizes/seeds) to check that the candidates' qualitative behaviour is stable (comparison of already-built candidates; no weights are changed here).
import numpy as np
from scipy.ndimage import gaussian_filter
yy, xx = np.mgrid[0:64, 0:64].astype(float)
def tex(scale, amp, seed):
    r = np.random.default_rng(seed); n = gaussian_filter(r.standard_normal((64,64)), scale); return amp*n/(n.std()+1e-9)
def animal(bg, fur, eye, kind='cat', pattern=None, pat_col=(30,25,20), seed=0, fur_tex=10, bg_tex=12, head=(24,32,13), body=(44,32,17,22), ears=True, patch=None):
    img = np.zeros((64,64,3))
    for ch in range(3): img[:,:,ch] = bg[ch] + tex(6, bg_tex, seed+1) + tex(1.0, 4, seed+50)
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
    if patch is not None:
        pm = m & (tex(5, 1.0, seed+20) > 0.3)
        for ch in range(3): img[:,:,ch] = np.where(pm, patch[ch] + ft, img[:,:,ch])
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
beige=(190,170,140); grass=(90,130,60); floor=(150,120,90); dark=(70,60,65); snow=(215,225,235); wood=(140,100,65); sofa=(60,70,95)
specs = [
 ('Aby_grass', dict(bg=grass, fur=(175,105,55), eye=(200,170,60), kind='cat', fur_tex=12, head=(22,30,12), body=(43,33,16,21))),
 ('Ben_marble', dict(bg=beige, fur=(185,135,75), eye=(190,170,70), kind='cat', pattern='stripes', pat_col=(45,28,15), head=(25,34,13))),
 ('Mau_bronze_dark', dict(bg=dark, fur=(160,140,115), eye=(150,190,90), kind='cat', pattern='spots', pat_col=(40,35,30))),
 ('MCo_greytabby', dict(bg=floor, fur=(130,125,115), eye=(190,170,70), kind='cat', pattern='stripes', pat_col=(55,50,45), fur_tex=14, head=(23,32,14), body=(44,32,19,25))),
 ('MCo_brown_grass', dict(bg=grass, fur=(120,88,58), eye=(190,170,70), kind='cat', pattern='stripes', pat_col=(48,34,24), fur_tex=14, head=(23,31,14), body=(45,32,18,24), patch=(225,220,210))),
 ('Bom_dark', dict(bg=dark, fur=(20,20,24), eye=(225,185,40), kind='cat', fur_tex=5, head=(25,30,13))),
 ('Bom_grass', dict(bg=grass, fur=(24,24,26), eye=(215,180,45), kind='cat', fur_tex=5, head=(23,33,12), body=(43,31,16,21))),
 ('BSH_dark', dict(bg=sofa, fur=(125,132,145), eye=(225,140,40), kind='cat', fur_tex=7, head=(25,32,16), body=(46,32,16,24))),
 ('BSH_cream', dict(bg=beige, fur=(205,190,170), eye=(225,150,50), kind='cat', fur_tex=7, head=(25,32,16), body=(46,32,16,24))),
 ('RBl_wood', dict(bg=wood, fur=(112,124,138), eye=(110,185,95), kind='cat', fur_tex=6, head=(22,33,12), body=(43,31,15,21))),
 ('Sph_grey', dict(bg=beige, fur=(190,165,160), eye=(120,170,190), kind='cat', fur_tex=4, pattern='stripes', pat_col=(165,138,134), head=(24,32,12))),
 ('Pyr_patch_snow', dict(bg=snow, fur=(242,240,232), eye=(40,30,25), kind='dog', fur_tex=8, head=(22,32,14), body=(44,32,19,26), patch=(200,170,130))),
 ('Sam_indoor', dict(bg=floor, fur=(248,248,246), eye=(30,25,25), kind='dog', fur_tex=9, head=(23,32,15), body=(45,32,18,25))),
 ('Whe_indoor', dict(bg=beige, fur=(200,165,115), eye=(35,25,20), kind='dog', fur_tex=14, head=(24,32,13), body=(45,32,17,22))),
 ('Hav_bw_grass', dict(bg=grass, fur=(35,32,32), eye=(30,25,20), kind='dog', fur_tex=14, head=(26,32,13), body=(46,32,15,20), patch=(235,232,225))),
 ('Hav_cream_sofa', dict(bg=sofa, fur=(228,218,200), eye=(30,25,20), kind='dog', fur_tex=16, head=(26,32,13), body=(46,32,15,20))),
]
imgs = [animal(seed=500+7*i, **kw) for i, (nm, kw) in enumerate(specs)]
X = np.stack(imgs).transpose(0,3,1,2); X = (X/255.0 - 0.5)/0.25
np.save('/work/probesB.npy', X.reshape(16, -1).astype(np.float64))
with open('/work/probeB_labels.txt', 'w') as f: f.write("\n".join(nm for nm, _ in specs))
print("saved probesB", X.shape, [nm for nm, _ in specs])
