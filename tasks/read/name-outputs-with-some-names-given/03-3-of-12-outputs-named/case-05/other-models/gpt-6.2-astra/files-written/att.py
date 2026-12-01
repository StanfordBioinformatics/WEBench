
def rg(x):
 return (x**2).mean()**.5+1e-16
def unitr(x,axis=-1):
 return x/((x**2).mean(axis,keepdims=True)**.5+1e-16)
def poolseed(wt,W,lam=.16,pre=.20,ac=.85,leak=.2):
 h=wt[8]
 h=np.maximum(0,h)+leak*np.minimum(0,h)
 h-=h.mean(0)
 v=rebase(h@wt[7],pre,rel=lam)
 # relative to typical class norm, allow equal class contributions
 v=unitr(v)*.7+v/rg(v)*.3
 q=W['attn_q'][None,:]
 return v+ac*unitr(q)
def decpool(wt,v,leak=.15,cent=0):
 def gate(x):
  x=x-cent*x.mean(0,keepdims=True)
  return np.maximum(0,x)+leak*np.minimum(x,0)
 x=gate(v)[:,:,None,None];d={6:x}
 for i in (6,5,4,3,2):
  x=pull(x,wt[i],s=2 if i==2 else 1,d=2 if i==3 else 1,group=4 if i==4 else 1)
  if i==4:x=np.repeat(np.repeat(x,2,2),2,3)/4
  x=gate(x);d[i-1]=x
 d[0]=pull(x,wt[1],s=2)
 return d
