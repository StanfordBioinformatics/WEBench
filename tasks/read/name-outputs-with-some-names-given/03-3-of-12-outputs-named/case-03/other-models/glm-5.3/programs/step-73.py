# WHY: For each unassigned unit (3,6,7,8,9,10), list the probes that activated it most,
# to infer what it recognizes.
import numpy as np, json, collections
np.set_printoptions(precision=2, suppress=True, linewidth=250)
meta_v3 = json.load(open('/work/meta_v3.json'))['meta']
dec = json.load(open('/work/dec_labels.json'))
tgt = json.load(open('/work/tgt_labels.json'))
cats = json.load(open('/work/cat_labels.json'))
data = [('/work/pass_12.npz', meta_v3[:16]), ('/work/pass_13.npz', meta_v3[16:32]),
        ('/work/pass_14.npz', meta_v3[32:]), ('/work/pass_15.npz', dec[:16]),
        ('/work/pass_16.npz', dec[16:]), ('/work/pass_17.npz', tgt),
        ('/work/pass_18.npz', cats)]
O_list = []; labels = []
for f, ml in data:
    O_list.append(np.load(f)['source__outputs'])
    labels.extend([m if isinstance(m,str) else m[0] for m in ml])
O = np.vstack(O_list)
print("total probes:", O.shape)
for u in [3,6,7,8,9,10]:
    idx = np.argsort(-O[:,u])[:10]
    print(f"\nu{u} top activations:")
    for i in idx:
        print(f"   {labels[i]:20s} {O[i,u]:6.2f}")
