# WHY: Descriptively compare prebuilt swap/identity hypotheses using pairwise logit contrasts from saved EXECUTE results.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
banks=[0,1,2,3,4,20,21,22,23,10,11,12,24]
records=[]
for p,b in enumerate(banks,1):
    o=np.load(f'/work/pass_{p}.npz')['source__outputs'].reshape(2,8,8)
    for r in range(2):
        records.append((b,o[r]))
np.savez('/work/executed_probe_index.npz',banks=np.array(banks))
pairs=[(0,3),(1,4),(2,6),(5,7)]
for a,b in pairs:
    print("\nOutput contrast",a,"minus",b,"for illustrated breeds",a,"and",b)
    for title,bs in [('face',range(10)),('bust',range(10,20)),('whole',range(20,30)),('all',range(50))]:
        rows=[o for bank,o in records if bank in bs]
        print(title,[(j,round(float(np.mean([o[j,a]-o[j,b] for o in rows])),3)) for j in [a,b]])
print("\nAll-breed mean logit table:")
L=np.mean([o for bank,o in records],axis=0)
print(L)
