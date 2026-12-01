# WHY: build targeted paired probe sets: (w1) white-dog factorial type{spitz,mountain} x fluff{hi,lo} x tint{pure white,cream} over 8 contexts, to see which attributes push unit 3 vs unit 2; (c1) cat variants (Abyssinian colours, Maine Coon mottled/striped/smoke/silver, Bengal spotted/marbled); (k1) Min Pin red / black&tan, Newfoundland brown / Landseer, Shiba black&tan / cream. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
S = render.SPECS
def mk(base, **kw):
    d = dict(S[base]); d.update(kw); return d
# ---------- whites ----------
wvars = {}
for ty in ('S', 'M'):
    for fl in ('hi', 'lo'):
        for tint in ('W', 'C'):
            d = dict(kind='dog', fur=(246, 246, 246) if tint == 'W' else (238, 228, 208), fur_amp=0.05,
                     fluff=0.14 if fl == 'hi' else 0.05, ruff=(fl == 'hi'))
            if ty == 'S':
                d.update(ears='erect', ear_size=0.8, tail='curl', smile=True, body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055)
            else:
                d.update(ears='floppy', tail='down', smile=False, body_thick=1.2, body_len=1.1, leg_len=0.2, leg_w=0.06)
            wvars[f'{ty}_{fl}_{tint}'] = d
wctx = [('portrait', 'grass'), ('portrait', 'snow'), ('portrait', 'indoor'), ('sit', 'grass'), ('sit', 'snow'), ('side', 'grass'), ('lie', 'grass'), ('lie', 'indoor')]
X = []; meta = []
for vn, sp in wvars.items():
    for k, (pose, bg) in enumerate(wctx):
        X.append(render.render(sp, pose, bg, 200+k)); meta.append((vn, pose, bg, 200+k))
X = np.array(X); print('whites', X.shape)
for i in range(4): np.save(f'/work/w1_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/w1_meta.json', 'w'))
# ---------- cats ----------
cvars = {
 'A1_ruddy': S['abyssinian'],
 'A2_sorrel': mk('abyssinian', fur=(205, 120, 70), pat_col=(140, 70, 35)),
 'M1_mottled': mk('maine_coon', fur=(105, 90, 75), pattern='spots', pat_f=5, pat_thr=0.0, pat_alpha=0.7),
 'M2_striped': S['maine_coon'],
 'M3_smoke': mk('maine_coon', fur=(45, 42, 42), fur_amp=0.4, pattern=None, white=[]),
 'M4_silver': mk('maine_coon', fur=(165, 165, 165), pat_col=(50, 50, 50)),
 'B1_spots': S['bengal'],
 'B2_marble': mk('bengal', fur=(215, 150, 85), pat_f=8, pat_thr=0.5),
}
cctx = [(p, b) for b in ('indoor', 'sofa') for p in ('portrait', 'sit', 'side', 'lie')]
X = []; meta = []
for vn, sp in cvars.items():
    for k, (pose, bg) in enumerate(cctx):
        X.append(render.render(sp, pose, bg, 300+k)); meta.append((vn, pose, bg, 300+k))
X = np.array(X); print('cats', X.shape)
for i in range(4): np.save(f'/work/c1_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/c1_meta.json', 'w'))
# ---------- min pin / newf / shiba variants ----------
kvars = {
 'P1_minpin_red': mk('min_pin', fur=(170, 95, 50), fur_amp=0.12, tan=[]),
 'P2_minpin_bt': S['min_pin'],
 'N1_newf_brown': mk('newfoundland', fur=(78, 52, 36), fur_amp=0.3),
 'N2_newf_landseer': mk('newfoundland', white=['chest', 'muzzle', 'paws', 'belly']),
 'S1_shiba_bt': mk('shiba', fur=render.BLACK, fur_amp=0.4, tan=['brows', 'legs']),
 'S2_shiba_cream': mk('shiba', fur=(236, 216, 186)),
}
kctx = [(p, b) for b in ('grass', 'indoor') for p in ('portrait', 'sit', 'side', 'lie')]
X = []; meta = []
for vn, sp in kvars.items():
    for k, (pose, bg) in enumerate(kctx):
        X.append(render.render(sp, pose, bg, 400+k)); meta.append((vn, pose, bg, 400+k))
X = np.array(X); print('k', X.shape)
for i in range(3): np.save(f'/work/k1_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/k1_meta.json', 'w'))
x = render.render(wvars['M_lo_C'], 'portrait', 'grass', 200)
print(render.ascii_img(x))
