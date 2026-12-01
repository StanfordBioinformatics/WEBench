# WHY: Compare weight affinities for achromatic versus color-coupled markings at different scales in each unit's salient region.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/fq.py').read());exec(open('/work/desc.py').read())
d=decode(bank(W,.14),leak=.15)
loc={0:(0,0),1:(-8,0),2:(-8,0),3:(-8,0),4:(4,0),5:(-22,0),6:(-8,0),7:(-2,0),8:(-4,0),9:(7,0),10:(0,0),11:(5,0)}
np.set_printoptions(precision=2,suppress=True,linewidth=150)
for l in (1,2,3):
 e=ekernels(W,l)
 rgb=np.fft.rfft2(e,s=(48,48),axes=(-2,-1))
 R,G,B=rgb.transpose(1,0,2,3)
 L=R+G+B; O=R-B; T=G-(R+B)*.5
 fy,fx=np.meshgrid(np.fft.fftfreq(48),np.fft.rfftfreq(48),indexing='ij')
 rad=np.hypot(fy,fx)
 z=d[l]-d[l].mean(0);s=2 if l==1 else 4
 yy,xx=np.meshgrid(np.arange(z.shape[2])-(z.shape[2]-1)/2,np.arange(z.shape[3])-(z.shape[3]-1)/2,indexing='ij')
 m=[]
 for u in range(12):
  y,x=loc[u]
  window0=np.exp(-.5*(((yy*s-y)/7.)**2+((xx*s-x)/9.)**2))
  a=(z[u]*window0).sum((1,2))
  m.append((a-a.mean())/(a.std()+1e-20))
 m=np.array(m)
 print('layer',l)
 for lo,hi in [(0,.1),(.1,.28),(.28,.72)]:
  mask=(rad>=lo)&(rad<hi)
  D={}
  for k,S in dict(Y=L,O=O,T=T).items():D[k]=(abs(S[:,mask])**2).mean(1)**.5
  for k,U,V in [('YO',L,O),('YT',L,T),('OT',O,T)]:
   A=(U[:,mask]*V[:,mask].conj()).mean(1).real
   D[k]=A/(D[k[0]]*D[k[1]])**.5
  print('band',lo,hi,'assoc Y,O,T,cross-YO,YT,OT for u0,6,9,4,5,10')
  print(assoc(m,D,lam=.7)[[0,6,9,4,5,10]])
