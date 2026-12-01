# WHY: Define and test a weights-only membership oracle: mean-logit alignment.
# The trunk is healthy, so g(x) for a photo of breed b should align with the
# breed's trunk template. From weights alone, the observable per-breed template
# is R_b - c (residual row). The alignment oracle predicts "member of group g"
# when argmax logits (after a small rotation in span{e_3,e_9,unaffected}) is in g.
# We test it on the 12 breed probes for consistency.
import numpy as np
Z = np.load('/work/pass_3.npz')['source__outputs']
nm = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
order = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']+['gen']*4
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]
print("probe -> top-3 logits:")
for i in range(16):
    z = Z[i]
    top = np.argsort(-z)[:3]
    print("%2d %-4s pred=%-4s z[pred]=%.2f  top3=%s" % (i, order[i], nm[int(top[0])], z[top[0]],
          [(nm[j], round(float(z[j]),2)) for j in top]))
# The fault signature: on member-breed photos, z_9 or z_3 should be inflated.
print("\nmember probes: z_target vs z_member:")
for i in [0,4,5,6,8,11]:
    z = Z[i]
    t = 9 if i in [0,5,6] else 3
    print("  %-4s (target %s): z_%d=%.2f vs z_self=%2d:%.2f" % (order[i], nm[t], t, z[t], i, z[i]))
print("\nunaffected probes:")
for i in [1,2,7,10]:
    z = Z[i]
    print("  %-4s argmax=%s z_self=%.2f" % (order[i], nm[int(np.argmax(z))], z[i]))
