# WHY: Construct intrinsic conv1 descriptors and compare them with the class-specific backprojected weight directions, centrally and by location.
src=r'''
import numpy as np
from scipy.ndimage import gaussian_filter
def descriptors(W):
 k=W['conv1_w']; lum=k.sum(1)
 dc=k.sum((2,3))
 R,G,B=dc.T
 # frequency band energies of each kernel projected onto luminance
 f=np.fft.fft2(lum,s=(48,48),axes=(-2,-1))
 p=abs(f)**2
 fy,fx=np.meshgrid(np.fft.fftfreq(48),np.fft.fftfreq(48),indexing='ij')
 rad=np.hypot(fy,fx)
 desc={ 'Lum':R+G+B, 'Warm':R-B, 'Grass':G-(R+B)/2, 'AbsLum':abs(R+G+B),
 'AbsWarm':abs(R-B), 'AbsG':abs(G-(R+B)/2),
 'AC':lum.std((1,2)), 'bias':W['conv1_b'] }
 for i,(l,r) in enumerate([(0,.10),(.10,.23),(.23,.39),(.39,.71)]):
  mask=(rad>=l)&(rad<r)
  desc['FQ_%d'%i]=np.sqrt(p[:,mask].mean(1))
 desc['H/V']=(p[:,abs(fx)>1.5*abs(fy)].mean(1))**.5-(p[:,abs(fy)>1.5*abs(fx)].mean(1))**.5
 desc['Diag']=p[:,(abs(fx)<1.5*abs(fy))&(abs(fy)<1.5*abs(fx))].mean(1)**.5-(p.mean((1,2)))**.5
 desc['norm']=(k**2).mean((1,2,3))**.5
 return desc
def zcol(v):
 return (v-v.mean(0))/(v.std(0)+1e-20)
def assoc(m, desc,lam=1,doz=True):
 # ridge alignment between weight summaries, normalize column scales
 A=zcol(np.stack(list(desc.values()),axis=1))
 t=(m-m.mean(1,keepdims=True))@A@np.linalg.inv(A.T@A/len(A)+lam*np.eye(A.shape[1]))
 return zcol(t) if doz else t
def window(y,i0,i1,j0,j1):
 s,l=y.shape[-2:]
 return y[:,:,round(s*i0):round(s*i1),round(l*j0):round(l*j1)].mean((2,3))
'''
open('/work/desc.py','w').write(src)
exec(src)
exec(open('/work/rw.py').read())
desc=descriptors(W)
np.set_printoptions(precision=1,suppress=True,linewidth=160)
print('columns: ',*desc.keys())
for l,inter in [(1,False),(.05,True)]:
 d=rev(W,leak=l,inter=inter)
 m=window(d[1],.2,.8,.25,.75)
 print('leak',l)
 print(assoc(m,desc))
 print('detailed central main conv1 weight preferences, scaled by rms across units')
 mats=m-m.mean(0)
 print((mats/np.mean(mats**2)**.5).round(1))
