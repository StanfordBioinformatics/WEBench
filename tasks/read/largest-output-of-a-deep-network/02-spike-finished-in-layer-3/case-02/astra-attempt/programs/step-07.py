# WHY: Certify the discarded terms are globally zero using exact inequalities, and prepare the certified witness for EXECUTE.
import pickle, sympy as sp, numpy as np
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms=d["forms"]
def decompose(n):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}; other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else: other[j-13]=c
    return {j:sp.factor(c) for j,c in remainder.items() if c}, ab, other
r38,a38,o38=decompose(38)
assert r38=={0:sp.Rational(1,524)} and not o38 and all(v<0 for v in a38.values())
epsilon=r38[0]
zero_upper={}
for n,pair in [(40,(9,13)),(67,(35,44)),(70,(35,44)),(72,(35,44))]:
    rem,ab,other=decompose(n)
    assert all(j==0 for j in rem)
    assert all(v<0 for v in ab.values())
    assert all(j==38 and c>=0 for j,c in other.items())
    f,g=(forms[q] for q in pair)
    assert all(f.get(j,0)==g.get(j,0) for j in range(1,13))
    separation=abs(f.get(0,0)-g.get(0,0))
    upper=sp.factor(rem.get(0,0)+other.get(38,0)*epsilon
                    -min(-ab[pair[0]],-ab[pair[1]])*separation)
    assert upper<0
    zero_upper[n]=upper
    print(f"R{n} preactivation global upper bound:",upper,float(upper))
with open("/work/exact_peak_certificate.pkl","rb") as f: cert=pickle.load(f)
cert["zero_upper"]=zero_upper
with open("/work/exact_peak_certificate.pkl","wb") as f: pickle.dump(cert,f)
answer=np.load("/work/answer.npz")
np.save("/work/maximiser.npy",answer["maximiser"][None,:])
print("Certified maximiser:",answer["maximiser"].tolist())
print("Certified maximum:",answer["maximum"].tolist())
