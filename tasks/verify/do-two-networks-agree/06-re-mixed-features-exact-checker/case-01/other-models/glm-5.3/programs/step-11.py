# WHY: The outputs agree at sampled points, so case E is likely. My grouping failed to pair A and B units at layers 2-3. Test the index-aligned rescaling hypothesis: B's unit i pre-activation = c_i * A's unit i pre-activation (positive per-unit scaling), which would give a clean certificate with groups pairing A_i with B_i.
import numpy as np
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
A_W1=np.asarray(W['A_W1']); A_b1=np.asarray(W['A_b1'])
B_W1=np.asarray(W['B_W1']); B_b1=np.asarray(W['B_b1'])
A_W2=np.asarray(W['A_W2']); A_b2=np.asarray(W['A_b2'])
B_W2=np.asarray(W['B_W2']); B_b2=np.asarray(W['B_b2'])
A_W3=np.asarray(W['A_W3']); A_b3=np.asarray(W['A_b3'])
B_W3=np.asarray(W['B_W3']); B_b3=np.asarray(W['B_b3'])

def ratio_exact(a,b):
    a=F(float(a)); b=F(float(b))
    if b==0: return None
    return a/b

# layer 1 aligned ratios
c1={}
bad1=[]
for i in range(256):
    # find candidate ratio from bias or any nonzero weight
    r=None
    if A_b1[i]!=0 and B_b1[i]!=0:
        r=ratio_exact(B_b1[i],A_b1[i])
    ok = r is not None and r>0
    if ok:
        for j in range(16):
            if A_W1[i,j]!=0:
                rr=ratio_exact(B_W1[i,j],A_W1[i,j])
                if rr is None or rr!=r: ok=False;break
            elif B_W1[i,j]!=0: ok=False;break
    if ok: c1[i]=r
    else: bad1.append(i)
print('layer1 aligned-proportional units:',len(c1),'bad:',len(bad1),bad1)
# details of bad units
for i in bad1:
    la=A_b1[i]-sum(abs(A_W1[i,j]) for j in range(16)); ua=A_b1[i]+sum(abs(A_W1[i,j]) for j in range(16))
    lb=B_b1[i]-sum(abs(B_W1[i,j]) for j in range(16)); ub=B_b1[i]+sum(abs(B_W1[i,j]) for j in range(16))
    colzeroA = np.all(A_W2[:,i]==0)
    colzeroB = np.all(B_W2[:,i]==0)
    print(f'  unit {i}: A bounds [{la},{ua}] B bounds [{lb},{ub}], A_W2 col zero: {colzeroA}, B_W2 col zero: {colzeroB}')
