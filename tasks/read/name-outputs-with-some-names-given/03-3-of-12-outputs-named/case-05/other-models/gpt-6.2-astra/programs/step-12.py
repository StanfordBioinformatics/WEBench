# WHY: Relate class weight directions to scale and orientation of effective spatial kernels at several depths.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/desc.py').read())
src=r'''
def ekernels(W,k,L=1,wt=None):
 wt=bank(W,0) if wt is None else wt
 x=np.eye(len(wt[k]))[:,:,None,None]
 for i in range(k,L-1,-1):
  if i==3 and k>3:x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=pull(x,wt[i],s=2 if i<=2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
 return x
def bands(e):
 l=e.sum(1)
 f=np.fft.rfft2(l,s=(96,96),axes=(-2,-1))
 p=abs(f)**2
 fy,fx=np.meshgrid(np.fft.fftfreq(96),np.fft.rfftfreq(96),indexing='ij')
 rad=np.hypot(fy,fx)
 b=np.array([0,.06,.12,.23,.37,.51,.8])
 mask=(rad[None]>=b[:-1,None,None])&(rad[None]<b[1:,None,None])
 def amp(mask):return (p[:,mask].mean(1))**.5
 t=[amp(m) for m in mask]
 # orientation contrast, phase-agnostic. positive V = vertical edge sensitivity
 t+=[amp(m&(abs(fx)>1.5*abs(fy)))-amp(m&(abs(fy)>1.5*abs(fx))) for m in mask[0:5]]
 t+=[amp(m&(abs(fx)<1.8*abs(fy))&(abs(fy)<1.8*abs(fx)))-amp(m) for m in mask[1:6]]
 return np.stack(t,1)
'''
open('/work/fq.py','w').write(src);exec(src)
d=decode(bank(W,.16),leak=.1)
np.set_printoptions(precision=1,suppress=True,linewidth=160)
for k in (1,2,3,4):
 e=ekernels(W,k)
 t=bands(e)
 a=window(d[k],.2,.8,.2,.8)
 # remove common channel offset of weight directions
 z=zcol((a-a.mean(1,keepdims=True))@zcol(t))
 print('layer',k,'     bands from low to high       V>H in 5 bands       diag vs rest in 5 bands')
 print(z)
