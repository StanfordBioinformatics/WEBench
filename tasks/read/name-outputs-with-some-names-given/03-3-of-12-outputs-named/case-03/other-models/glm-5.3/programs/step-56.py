# WHY: Fix the corrupted line in tmpl.py (32) and rerun.
src = open('/work/tmpl.py').read()
bad = "G1 = conv_adj(G2, Wd['conv2_w'], 32,  aggregation32, stride=(2,2), pad=(2,1))"
good = "G1 = conv_adj(G2, Wd['conv2_w'], 32, 32, stride=(2,2), pad=(2,1))"
assert bad in src
open('/work/tmpl.py','w').write(src.replace(bad, good))
print("fixed")
