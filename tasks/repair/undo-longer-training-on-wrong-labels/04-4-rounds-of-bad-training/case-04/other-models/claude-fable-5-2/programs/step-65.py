# WHY: Build a third probe set of 16 unaffected-like cartoons (ruddy/tan/golden/silver/tabby cats on varied backgrounds) to check the gate-2-critical property that the final candidate keeps the source network's coarse decisions on unaffected-looking inputs (e.g. tan cats are not captured by Wheaten Terrier, grey tabbies by Russian Blue). Comparison of an already-built candidate with the source; no weights are changed.
import numpy as np
from scipy.ndimage import gaussian_filter
yy, xx = np.mgrid[0:64, 0:64].astype(float)
def tex(scale, amp, seed):
    r = np.random.default_rng(seed); n = gaussian_filter(r.standard_normal((64,64)), scale); return amp*n/(n.std()+1e-9)
def cat(bg, fur, eye, pattern=None, pat_col=(30,25,20), seed=0, fur_tex=10, bg_tex=12, head=(24,32,13), body=(44,32,17,22), patch=None):
    img = np.zeros((64,64,3))
    for ch in range(3): img[:,:,ch] = bg[ch] + tex(6, bg_tex, seed+1) + tex(1.0, 4, seed+50)
    m = (((yy-body[0])/body[2])**2 + ((xx-body[1])/body[3])**2 < 1) | ((yy-head[0])**2 + (xx-head[1])**2 < head[2]**2)
    for sx in (-1, 1):
        cx = head[1] + sx*8; m |= (yy < head[0]-6) & (yy > head[0]-19) & (np.abs(xx-cx) < (yy-(head[0]-19))*0.55)
    ft = tex(1.2, fur_tex, seed+7) + tex(3, fur_tex*0.6, seed+8)
    for ch in range(3): img[:,:,ch] = np.where(m, fur[ch] + ft, img[:,:,ch])
    if patch is not None:
        pm = m & (tex(5, 1.0, seed+20) > 0.3)
        for ch in range(3): img[:,:,ch] = np.where(pm, patch[ch] + ft, img[:,:,ch])
    if pattern is not None:
        pn = tex(1.6, 1.0, seed+9) if pattern == 'spots' else np.sin(xx*0.9 + 2*tex(4,1,seed+10))
        pm = m & (pn > (0.9 if pattern == 'spots' else 0.55))
        for ch in range(3): img[:,:,ch] = np.where(pm, pat_col[ch], img[:,:,ch])
    for sx in (-1, 1):
        ey, ex = head[0]-2, head[1]+sx*5
        me = (yy-ey)**2 + (xx-ex)**2 < 2.6**2; mp = (yy-ey)**2 + (xx-ex)**2 < 1.2**2
        for ch in range(3): img[:,:,ch] = np.where(me, eye[ch], img[:,:,ch]); img[:,:,ch] = np.where(mp, 10, img[:,:,ch])
    mn = (np.abs(yy-(head[0]+4)) < 1.6) & (np.abs(xx-head[1]) < 2.2)
    for ch in range(3): img[:,:,ch] = np.where(mn, 150, img[:,:,ch])
    for ch in range(3): img[:,:,ch] = gaussian_filter(img[:,:,ch], 0.7)
    return np.clip(img, 0, 255)
beige=(190,170,140); grass=(90,130,60); floor=(150,120,90); dark=(70,60,65); wood=(140,100,65); sofa=(60,70,95); white=(225,225,220); tile=(175,180,185)
ye=(200,170,60); gr=(150,190,90)
specs = [
 ('Aby_tan_beige', dict(bg=beige, fur=(195,150,95), eye=ye, fur_tex=12)),
 ('Aby_ruddy_wood', dict(bg=wood, fur=(170,100,55), eye=ye, fur_tex=12, head=(23,30,12))),
 ('Aby_fawn_white', dict(bg=white, fur=(205,165,120), eye=ye, fur_tex=10)),
 ('Aby_orange_sofa', dict(bg=sofa, fur=(200,125,60), eye=ye, fur_tex=12, head=(25,34,13))),
 ('Aby_sorrel_tile', dict(bg=tile, fur=(185,115,70), eye=ye, fur_tex=11)),
 ('Aby_tan_grass', dict(bg=grass, fur=(200,160,110), eye=ye, fur_tex=12, body=(44,32,16,21))),
 ('Ben_gold_spots_wood', dict(bg=wood, fur=(200,150,85), eye=ye, pattern='spots', pat_col=(45,28,15))),
 ('Ben_gold_spots_white', dict(bg=white, fur=(195,145,80), eye=ye, pattern='spots', pat_col=(40,25,15), head=(23,33,13))),
 ('Ben_marble_floor', dict(bg=floor, fur=(180,130,70), eye=ye, pattern='stripes', pat_col=(50,30,15))),
 ('Ben_snow_spots_sofa', dict(bg=sofa, fur=(215,195,165), eye=gr, pattern='spots', pat_col=(90,65,45))),
 ('Mau_silver_spots_beige', dict(bg=beige, fur=(180,178,172), eye=gr, pattern='spots', pat_col=(45,45,45))),
 ('Mau_silver_spots_wood', dict(bg=wood, fur=(170,170,168), eye=gr, pattern='spots', pat_col=(40,40,40), head=(23,31,12))),
 ('Mau_bronze_spots_tile', dict(bg=tile, fur=(170,140,105), eye=gr, pattern='spots', pat_col=(50,35,25))),
 ('MCo_brown_tabby_beige', dict(bg=beige, fur=(125,95,65), eye=ye, pattern='stripes', pat_col=(50,35,25), fur_tex=14, head=(23,32,14), body=(44,32,19,25), patch=(230,225,215))),
 ('MCo_grey_tabby_grass', dict(bg=grass, fur=(135,130,122), eye=ye, pattern='stripes', pat_col=(55,50,45), fur_tex=14, head=(23,32,14), body=(44,32,19,25), patch=(230,228,222))),
 ('MCo_red_tabby_wood', dict(bg=wood, fur=(190,120,65), eye=ye, pattern='stripes', pat_col=(120,60,25), fur_tex=14, head=(23,32,14), body=(44,32,19,25))),
]
imgs = [cat(seed=900+11*i, **kw) for i, (nm, kw) in enumerate(specs)]
X = np.stack(imgs).transpose(0,3,1,2); X = (X/255.0 - 0.5)/0.25
np.save('/work/probesC.npy', X.reshape(16, -1).astype(np.float64))
with open('/work/probeC_labels.txt', 'w') as f: f.write("\n".join(nm for nm, _ in specs))
print("saved probesC", X.shape)
