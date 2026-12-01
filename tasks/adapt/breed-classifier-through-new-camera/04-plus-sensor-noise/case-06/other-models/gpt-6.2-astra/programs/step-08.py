# WHY: Measure spatial-band and DC fractions of source and composed candidate filter norms using the inferred power-spectrum metric.
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f
M=m.setup(W,False); c=f.build(W,.65,report=False)
N=m.N;F=m.F
H=np.outer(m.bd,m.bd); HB=np.fft.fft2(np.roll(np.pad(H,((0,N-11),(0,N-11))),(-5,-5),axis=(0,1))).real
def ft(w):
    return np.fft.fft2(w.reshape(-1,3,3,5),s=(N,N),axes=(-2,-1))
def power(A,B,mask):
    return np.einsum('ocxy,cdxy,odxy,xy->o',A.conj(),M,B,mask,optimize=True).real/N**2
ww=ft(m.w); vw=np.einsum('ocxy,oc,cd->odxy',ft(c['wp']),c['params'][0],m.cmix)*HB
bins=[(0,.075),(.075,.16),(.16,.25),(.25,1.)]
print('ID: fractions of source norm^2 by band and coherent recovered/source ratios')
for i in [0,1,2,3,5,12,20,23,24,25,28,30]:
    p1=[]; p2=[]
    for lo,hi in bins:
        mask=(F>=lo)&(F<hi);p1.append(power(ww[i:i+1],ww[i:i+1],mask)[0]);p2.append(power(ww[i:i+1],vw[i:i+1],mask)[0])
    print(i,np.round(p1/np.sum(p1),2),np.round(np.array(p2)/p1,2))
print('camera half power and grid sample strengths at axial .125,.25,.375',HB[0,[8,16,24]])
