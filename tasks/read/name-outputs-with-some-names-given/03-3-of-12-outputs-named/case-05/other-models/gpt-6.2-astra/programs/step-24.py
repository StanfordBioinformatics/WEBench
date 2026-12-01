# WHY: Quantify shape and directional energy of the most textured spatial regions in multiple class-weight decompositions.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read())
exec(open('/work/desc.py').read());exec(open('/work/dmap.py').read());exec(open('/work/fq.py').read());exec(open('/work/sd.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=150)
def locshape(z,thr=.45):
 h,w=z.shape
 x,y=np.meshgrid((np.arange(w)-(w-1)/2)*2.,(np.arange(h)-(h-1)/2)*2.)
 z=z*(abs(x)<32)*(abs(y)<32)
 v=np.maximum(0,z-thr*z.max())
 if v.sum()<1e-20:return np.zeros(5)
 v/=v.sum()
 X=(v*x).sum();Y=(v*y).sum()
 return np.array([X,Y,(v*(x-X)**2).sum()**.5,(v*(y-Y)**2).sum()**.5,z.max()])
for name,d in [('reverse',decode(bank(W,.18),leak=.12)),('attention',decpool(bank(W,.18),poolseed(bank(W,.18),W),cent=.25)),('gram',sgdec(W)[0])]:
 z,k=descmaps(W,d,s=1.4)
 print(name,'x,y,spread-horiz,spread-vert,rel magnitude central AC')
 r=np.stack([locshape(t) for t in z[:,6]])
 r[:,-1]/=r[:,-1].max()
 print(r[[0,4,5,6,9,10]])
# Contrast scale and orientation in the texture-rich parts specifically.
d=decode(bank(W,.15),leak=.12)
loc={0:(0,0),4:(0,0),5:(-22,0),6:(-9,0),9:(7,0),10:(0,0)}
for l in [1,2,3]:
 z=d[l]-d[l].mean(0)
 e=ekernels(W,l)
 s=(2 if l==1 else 4)
 yy,xx=np.meshgrid(np.arange(z.shape[2])-(z.shape[2]-1)/2,np.arange(z.shape[3])-(z.shape[3]-1)/2,indexing='ij')
 b=bands(e)
 print('layer',l,'bands strongest positive vs population, and V>H contrast')
 for u,(y,x) in loc.items():
  mask=np.exp(-.5*(((yy*s-y)/7.)**2+((xx*s-x)/9.)**2))
  v=(z[u]*mask).sum((1,2)); v=(v-v.mean())/(v.std()+1e-16)
  print(u,(v@zcol(b)/len(b)).round(2)[:11])
