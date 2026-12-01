# WHY: Render 16 final probes: 8 proper tricolor Beagles (black saddle, TAN head/ears,
# white blaze/chest/paws - the key fix: beagle head is tan, not white) and 8 English
# Setters (white with dense orange belton speckles, feathered ears).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd

probes = []; labels = []
def add(name, im):
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# Proper tricolor Beagle: TAN base (head/ears/legs), black saddle on back, white chest/blaze/paws
for k in range(8):
    tan = [172+k*4, 116+k*3, 60+k*2]
    sp = dict(head_size=0.92, fluff=0.18, ear='drop', ear_len=1.45, size=0.70, tail='drop',
        base=tan, nose=[30,26,23], muzzle_len=1.05, muzzle_w=0.92, head_scale=0.92,
        patterns=[['saddle',[45,42,40]],['white_chest',[250,248,245]],
                  ['white_paws',[250,248,245]],['blaze',[250,248,245]]])
    pose = 'stand_dog' if k%2==0 else 'portrait'
    add(f'beagle{k}', rd.render(sp, pose, np.random.default_rng(11100+k)))

# English Setter: white base, DENSE orange belton ticking, long feathered ears
for k in range(8):
    sp = dict(head_size=1.0, fluff=0.5, ear='drop', ear_len=1.5, size=0.88, tail='drop',
        base=[251,249,246], nose=[30,26,23], muzzle_len=1.25, muzzle_w=0.82, head_scale=1.0,
        patterns=[['ticking',[210,128,66]],['cheeks',[216,142,78]]])
    sp['tick_thr'] = 0.15 + 0.12*k   # increasingly dense belton
    pose = 'stand_dog' if k%2==0 else 'portrait'
    add(f'setter{k}', rd.render(sp, pose, np.random.default_rng(11200+k)))

np.save('/work/in_final.npy', np.array(probes))
json.dump(labels, open('/work/final_labels.json','w'))
print("rendered", len(probes), labels[:4], "...")
