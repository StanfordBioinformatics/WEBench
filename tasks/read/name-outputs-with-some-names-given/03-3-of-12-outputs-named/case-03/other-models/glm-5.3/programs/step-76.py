# WHY: Render 16 confirmation probes: 5 English Setter (dense orange belton, feathered ears),
# 5 Wheaten (soft beige wavy coat, beard), 3 Birman (white gloves, round head, medium mask),
# 3 Siamese (very dark full mask, huge ears, slim short coat).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd, render6 as rd6

probes = []; labels = []
def add(name, im):
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# English Setter: white + dense orange belton; dense ticking via low threshold
for k in range(5):
    sp = dict(head_size=1.0, fluff=0.65, ear='drop', ear_len=1.45, size=0.88, tail='drop',
        base=[250,248,245], nose=[30,26,23], muzzle_len=1.25, muzzle_w=0.82, head_scale=1.0,
        patterns=[['ticking',[208,125,62]],['cheeks',[214,140,74]]])
    sp['tick_thr'] = 0.35 + 0.1*k
    pose = 'portrait' if k%2==0 else 'stand_dog'
    add(f'setter{k}', rd.render(sp, pose, np.random.default_rng(9100+k)))

# Wheaten: soft warm beige, wavy coat, beard, drop ears
for k in range(5):
    base = [222,198,152] if k<3 else [214,188,140]
    sp = dict(head_size=1.0, fluff=0.55, ear='drop', ear_len=0.95, size=0.78, tail='drop',
        base=base, nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
        patterns=[['beard',[236,212,166]]])
    pose = 'portrait' if k%2==0 else 'stand_dog'
    add(f'wheaten{k}', rd.render(sp, pose, np.random.default_rng(9200+k)))

# Birman: round head, medium seal mask, white gloves (sit pose showing paws)
for k in range(3):
    sp = dict(head_size=1.06, fluff=0.48, mask_h=0.72, mask_w=0.80, mask_off=0.06,
        base=[240,230,210], point=[92,74,60], gloves=True, nose=[190,150,145],
        iris=[100,150,205], paw_points=True)
    add(f'birman{k}', rd6.colorpoint_cat(sp, np.random.default_rng(9300+k), 'sit' if k<2 else 'portrait'))

# Siamese: wedge head, huge ears, very dark full mask, slim short coat
for k in range(3):
    sp = dict(head_size=0.88, fluff=0.06, mask_h=0.95, mask_w=0.95, mask_off=0.0,
        base=[236,225,202], point=[42,35,30], gloves=False, nose=[60,52,46],
        iris=[100,150,205], paw_points=True)
    add(f'siamese{k}', rd6.colorpoint_cat(sp, np.random.default_rng(9400+k), 'sit' if k<2 else 'portrait'))

np.save('/work/in_conf.npy', np.array(probes))
json.dump(labels, open('/work/conf_labels.json','w'))
print("rendered", len(probes), labels)
