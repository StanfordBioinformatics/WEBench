# WHY: Build alternate backprojections using regularized powers of the filter Gram matrices (all quantities are weight-derived).
src=r'''
import numpy as np
def rebase(w,exp=0.,dc=.25,rel=.25):
 if not exp:return w.copy()
 v=w.reshape(len(w),-1)
 C=v@v.T
 if w.ndim==4:
  q=w.sum((2,3))
  # include spatial DC contribution in the Gram
  C=(1-dc)*C+dc*q@q.T
 s,e=np.linalg.eigh(C)
 m=s.mean()
 inv=(np.maximum(0,s)/m+rel)**(-exp)
 return ((e*inv)@e.T@v).reshape(w.shape)
def bank(W,exp=.4,ex1=None,ex2=None,dc=.25,rel=.25):
 wt={}
 for i in range(1,7):
  w=W['conv%d_w'%i].copy()
  if i==4:
   w[:,np.arange(24),:,:] # copy has grouped layout
   w[np.arange(96),np.arange(96)%24,1,1]+=1
   w=np.concatenate([rebase(s,exp,dc,rel) for s in np.array_split(w,4)])
  else: w=rebase(w,exp if i>1 or ex1 is None else ex1,dc,rel)
  wt[i]=w
 wt[7]=rebase(W['fc1_w'],exp,dc,rel)
 out=W['fc2_w']-W['fc2_w'].mean(0)
 wt[8]=rebase(out,exp if ex2 is None else ex2,dc,rel)
 return wt
def decode(wt,leak=.15,center=1,hs=None,topnorm=0):
 def gate(x):
  x=x-center*x.mean(0,keepdims=True)
  if topnorm:
   q=np.sum(x.reshape(len(x),-1)**2,axis=1)**.5
   x=x*((q+1e-16)/q.mean()).reshape((-1,)+(1,)*(x.ndim-1))**-topnorm
  return np.maximum(x,0)+leak*np.minimum(x,0)
 h=gate(wt[8]) if hs is None else hs
 d={7:h}
 x=gate(h@wt[7])[:,:,None,None]
 d[6]=x
 for i in (6,5,4,3,2):
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4: x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=gate(x)
  d[i-1]=x
 d[0]=pull(x,wt[1],s=2)
 return d
'''
open('/work/inv.py','w').write(src)
exec(open('/work/rw.py').read())
exec(src)
exec(open('/work/desc.py').read())
desc=descriptors(W)
np.set_printoptions(precision=1,suppress=True,linewidth=150)
for exp in [0,.35,.7,1.0]:
 d=decode(bank(W,exp=exp,ex1=.25),leak=.1)
 a=assoc(window(d[1],.2,.8,.25,.75),desc)
 print('exp',exp, 'Lum,Warm,Grass,AbsLum,AbsWarm,AbsG,AC,FQ1,H/V')
 print(a[:,[0,1,2,3,4,5,6,9,12]])
