# WHY: Correct the exact-rational verifier and summarize saved EXECUTE results without rerunning networks.
import numpy as np
import sympy as sp
s=np.load('/work/source_arrays.npz')
a=np.load('/work/algebra.npz')
b=np.load('/work/construction_bounds.npz')
t=np.load('/work/answer.npz')
def M(x):
    v=np.asarray(x,dtype=np.float64)
    if v.ndim==1:
        v=v[:,None]
    return sp.Matrix(v.shape[0],v.shape[1],[sp.Rational(float(z)) for z in v.flat])
def diag(x): return sp.diag(*list(M(x)))
half=sp.Rational(1,2)
eps=sp.Rational(1,2**40)

for k in (1,2,3):
    assert M(a[f'D{k}'])*M(a[f'R{k}'])==M(s[f'src_W{k}'])
    assert M(a[f'D{k}'])*M(a[f'd{k}'])==M(s[f'src_b{k}'])

lo,hi=M(s['box_lo']),M(s['box_hi'])
mid=(lo+hi)/2
Sx=np.exp2(np.ceil(np.log2(2*(s['box_hi']-s['box_lo']))))
xoffset=mid-M(Sx)/2
S1,S2,S4,Sl=(M(b[k]) for k in ('S1','S2','S4','Sl'))
DS1,DS2,DS4,DSl=(sp.diag(*list(v)) for v in (S1,S2,S4,Sl))
R1,R2,R3=(M(a[f'R{k}']) for k in (1,2,3))
D1,D2,D3=(M(a[f'D{k}']) for k in (1,2,3))
E1,E2,E3=(M(np.abs(a[f'D{k}'])) for k in (1,2,3))
d1,d2,d3=(M(a[f'd{k}']) for k in (1,2,3))

e={}
e['A1']=sp.zeros(17,5); e['b1']=sp.zeros(17,1)
e['A1'][:10,:]=DS1.inv()*R1
e['b1'][:10,:]=DS1.inv()*d1
e['A1'][10:15,:]=diag(1/Sx)
e['b1'][10:15,:]=-diag(1/Sx)*xoffset
H1=sp.zeros(14,17)
H1[:,:10]=half*E1*DS1
H1[:,10:15]=half*M(s['src_W1'])*diag(Sx)
h1const=half*(M(s['src_W1'])*xoffset+M(s['src_b1']))
e['A2']=sp.zeros(11,17); e['b2']=sp.zeros(11,1)
e['A2'][:9,:]=eps*DS2.inv()*R2*H1
e['b2'][:9,:]=eps*DS2.inv()*(R2*h1const+d2)
e['A3']=sp.zeros(11,11); e['b3']=sp.zeros(11,1)
e['A3'][:9,:9]=-sp.eye(9)
Cabs=half*R3*E2; Clin=half*R3*D2
e['A4']=sp.zeros(15,11); e['b4']=sp.zeros(15,1)
e['A4'][:9,:9]=-DS4.inv()*DS2/eps
e['A4'][9:,:9]=-DSl.inv()*Clin*DS2/eps
e['b4'][9:,:]=sp.ones(6,1)/2+DSl.inv()*d3
P3=(Cabs*DS4).row_join(DSl)
q3=-Sl/2
Oabs=half*M(s['src_V'])*E3
Olin=half*M(s['src_V'])*D3
e['A5']=sp.zeros(11,15); e['b5']=sp.zeros(11,1)
e['A5'][:6,:]=P3; e['b5'][:6,:]=q3
e['A5'][6:8,:]=Olin*P3
e['b5'][6:8,:]=Olin*q3+M(b['shift'])
e['V']=sp.zeros(2,11)
e['V'][:,:6]=Oabs; e['V'][:,6:8]=sp.eye(2)
e['c']=M(s['src_c'])-M(b['shift'])
for name in e:
    assert e[name]==M(t[name]),name
print("Exact rational construction identities verified for all 12 submitted tensors.")

max_abs=0.; max_scaled=0.; points=0
for i in range(1,9):
    p=np.load(f'/work/pass_{i}.npz')
    src=p['source__outputs']
    dst=p['answer__outputs']
    err=np.abs(dst-src)
    max_abs=max(max_abs,float(np.max(err)))
    max_scaled=max(max_scaled,float(np.max(err/np.maximum(1,np.abs(src)))))
    points+=len(src)
print("EXECUTE passes analyzed: 1–8")
print("Total test entries:",points)
print("Maximum absolute error:",max_abs)
print("Maximum error / max(1, abs(source)):",max_scaled)
assert max_scaled<=1e-5
np.savez('/work/verification_summary.npz',
         max_abs=max_abs,max_scaled=max_scaled,points=points)
