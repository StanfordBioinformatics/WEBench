# WHY: Enumerate the FSM's transition table from the verified unit recurrences
# (pure weight analysis), and identify the 16 states' meaning.
import numpy as np, itertools
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
def step(h, x0, x1, h12):
    o = {}
    o[1]  = max(h[5]/16+h[9]/16+h[14]/16+h[35]/2-(x0+x1)/32-1/16, 0)
    o[5]  = max(h[17]*2+h[18]/8+h[29]/8+h[33]*8+(x0-x1)/2-1, 0)
    o[35] = max(h[17]/4+h[18]/64+h[29]/64+h[33]-(x0+x1)/16-1/8, 0)
    o[33] = max(h[1]*2+h[10]/64-h12*2+h[22]/2+h[23]/128-(x0-x1)/16, 0)
    o[37] = max(h[1]*2+h[10]/64-h12*2+h[22]/2+h[23]/128+(x0-x1)/16, 0)
    o[22] = max(h[1]*4+h[10]/32-h12*4+h[22]+h[23]/64+(x0+x1)/8, 0)
    o[23] = h23 = max(h[5]*16+h[9]*16+h[14]*16+h[35]*128+(x0+x1)*8-16, 0)
    o[10] = max(h[11]*8+h[37]*64+h[38]*4+h[40]*2-4*x0+4*x1-8, 0)
    o[11] = max(h[11]+h[37]*8+h[38]/2+h[40]/4+(x0-x1)/2-1, 0)
    o[38] = max(h[17]*4+h[18]/4+h[29]/4+h[33]*16-x0+x1-2, 0)
    o[40] = max(h[11]*4+h[37]*32+h[38]*2+h[40]-2*x0-2*x1-4, 0)
    o[17] = max(h[5]/2+h[9]/2+h[14]/2+h[35]*4+(x0-x1)/4-0.5, 0)
    o[9]  = max(h[5]+h[9]+h[15]/1 if False else h[14]+h[35]*8-x0/2+x1/2-1, 0)
    o[14] = max(h[17]*2+h[18]/8+h[29]/8+h[33]*8+(x0+x1)/2-1, 0)
    o[18] = max(h[1]*128+h[10]-h12*128+h[22]*32+h[23]/2-4*x0-4*x1, 0)
    o[29] = max(h[11]*8+h[37]*64+h[38]*4+h[40]*2+4*x0+4*x1-8, 0)
    return o
# transition table: from one-hot state, for each combo
base = {u: 0.0 for u in units}
print("transitions (one-hot in, one-hot out):")
tab = {}
for u in units:
    for (x0,x1) in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        h = dict(base); h[u] = {1:0.0625,5:1.0,9:1.0,10:8.0,11:1.0,14:1.0,17:0.5,18:8.0,22:0.25,23:16.0,29:8.0,33:0.125,35:0.125,37:0.125,38:2.0,40:4.0}[u]
        o = step(h, x0, x1, 1/16)
        hot = [uu for uu in units if o[uu] > 0]
        tab[(u,(x0,x1))] = (hot, o)
        print(f"from u{u:2d} combo ({x0:+d},{x1:+d}) -> hot: {hot}  values: {[round(o[hh],6) for hh in hot]}")
