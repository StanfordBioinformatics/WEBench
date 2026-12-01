# WHY: Decompose globally valid symbolic preactivations into affine terms,
# absolute-value penalties, and nonlinear parents; identify provably zero terms.
import numpy as np, pickle
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
atoms={a['index']:a for a in m['atoms']}
ids=d['ids']; n=len(ids)
zero={ids[12+q] for q,u in enumerate(d['U']) if u < -1e-8}
affine={j:a['form'] for j,a in atoms.items() if not np.any(a['form'][13:])}
decomp={}
for j in ids[12:]:
    f=atoms[j]['form']
    rest=np.zeros(13)
    rest[:min(13,len(f))]=f[:13]
    ab=[]; parents=[]
    for z in np.flatnonzero(f[13:]):
        v=int(z+12); coeff=f[v+1]
        if v in zero: continue
        if v in affine:
            af=np.pad(affine[v],(0,max(0,13-len(affine[v]))))[:13]
            rest += (coeff/2)*af
            ab.append((v,coeff/2))
        else:
            parents.append((v,coeff))
    decomp[j]=(rest,ab,parents)
    if not parents and np.all(rest[1:]==0) and rest[0]<=0 and all(c<=0 for _,c in ab):
        zero.add(j)
print("Provably zero terms:",len(zero))
print("OUTPUT affine:",m['output'][:13])
for j in ids[12:]:
    if j in zero or j in affine: continue
    rest,ab,parents=decomp[j]
    print(f"r{j-12} (L{atoms[j]['layer']},U{atoms[j]['unit']}), output weight {d['c'][ids.index(j)]}:")
    print("  affine remainder:",rest)
    print("  absolute-value terms:",[(f"f{v-12}",c) for v,c in ab])
    print("  nonlinear parents:",[(f"r{v-12}",c) for v,c in parents])
pickle.dump(dict(zero=zero,affine=affine,decomp=decomp),open('/work/decomp.pkl','wb'))
