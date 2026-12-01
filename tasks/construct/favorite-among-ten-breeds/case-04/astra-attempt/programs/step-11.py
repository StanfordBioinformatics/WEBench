# WHY: Compose convolution/pooling coefficient operators, compress the head
# weights, and add an explicitly specified hinge approximation to the omitted
# rectifier. No source or candidate is evaluated on an input.
import numpy as np, sys
from pathlib import Path
p=Path('/work/weight_design.py')
s=p.read_text().replace('seeds=32,input_center=None):',
                        'seeds=32,input_center=None,bias_metric=1.0):')
s=s.replace('G[-1,-1]=1.0','G[-1,-1]=bias_metric')
p.write_text(s)
sys.path.insert(0,'/work')
from weight_design import merge, spatial_metric
W=np.load('/work/source_weights.npz'); F=np.load('/work/front.npz')
L=np.load('/work/late_factors.npz'); D=np.load('/work/spatial_decoder.npz')
S=W['subset'].astype(int)
V=W['fc2_w'][S].copy(); V-=V.mean(0)
v_b=W['fc2_b'][S].copy(); v_b-=v_b.mean()
D5=D['D5']
# Coefficients of uniform pooling after the sixth convolution.
P65=np.zeros((128,128,8,8))
for ky in range(7):
    dy=ky-3
    for y in range(8):
        yi=y+dy
        if 0<=yi<8:
            P65[:,:,yi,:]+=W['conv6_w'][:,:,ky,0][:,:,None]/64
# Compose those coefficients with the nonnegative spatial decoder.
P64=np.zeros((128,16,8,8))
for iy in range(3):
    dy=iy-1
    ys=np.arange(max(0,-dy),min(8,8-dy))
    yt=ys+dy
    for ix in range(9):
        dx=ix-4
        xs=np.arange(max(0,-dx),min(8,8-dx))
        xt=xs+dx
        if not len(ys) or not len(xs): continue
        block=np.einsum('oiyx,ir->oryx',
                        P65[:,:,ys[:,None],xs[None,:]],D5[:,:,iy,ix],optimize=True)
        P64[:,:,yt[:,None],xt[None,:]]+=block
Kpre=P64.reshape(128,1024)
# Fixed affine offsets for the omitted half-wave rectifier.
m6=L['normoffset6'].copy()
G6=L['G6']; sd=np.sqrt(np.maximum(np.diag(G6),1e-12))
R=G6/(sd[:,None]*sd[None,:])
Grect=(.5-1/(2*np.pi))*sd[:,None]*sd[None,:]*(.7*R+.3*R*R)
attn_shift=.25*(Grect@W['attn_q'])
attn_shift=np.clip(attn_shift,-.35*m6,.5*m6)
m6pool=m6+attn_shift
Khead=W['fc1_w']@(.5*Kpre)
head_center=W['fc1_b']+W['fc1_w']@m6pool
bhead=head_center-Khead.sum(1)
coords=[(y,x) for y in range(8) for x in range(8)]
Cs=spatial_metric(coords)
metric=np.kron(D['C4'],Cs)
importance=(V*V).sum(0)
H32,b32,D32,_,st32=merge(Khead,bhead,np.ones(128),32,metric,importance,
                        seeds=72,input_center=np.ones(1024))
H48,b48,D48,_,st48=merge(Khead,bhead,np.ones(128),48,metric,importance,
                        seeds=48,input_center=np.ones(1024))
# An analytic two-hinge surrogate:
# .5*p+c + .5*relu(p-2c) + .5*relu(-p-2c).
# The final two terms correct negative/positive excursions beyond the affine band.
tau6=L['tau6']
c=m6pool-.5*tau6
threshold=2*np.maximum(c,.05)
hinge_K=np.r_[Kpre,-Kpre]
hinge_center=np.r_[tau6-threshold,-tau6-threshold]
hinge_b=hinge_center-hinge_K.sum(1)
# Smooth, norm-based head slope, defined entirely from affine coefficients.
head_var=np.einsum('oi,ij,oj->o',Khead,metric,Khead,optimize=True)
slope=.5+.5*head_center/np.sqrt(head_center**2+np.maximum(head_var,1e-12))
J=.5*((V*slope[None,:])@W['fc1_w'])
J2=np.c_[J,J]
HC,bC,DC,_,stC=merge(hinge_K,hinge_b,np.ones(256),16,metric,(J2*J2).sum(0),
                     seeds=72,input_center=np.ones(1024),bias_metric=.3)
base={k:F[k].astype(np.float64) for k in
      ['c1_w','c1_b','c2_w','c2_b','c3_w','c3_b']}
base['c4_w']=D['k4'][:,:,None,None].astype(np.float64)
base['c4_b']=D['b4'].astype(np.float64)
plain=dict(base,f1_w=H48,f1_b=b48,f2_w=V@D48,f2_b=v_b)
hybrid=dict(base,f1_w=np.r_[H32,HC],f1_b=np.r_[b32,bC],
            f2_w=np.c_[V@D32,J2@DC],f2_b=v_b)
np.savez('/work/plain_head.npz',**{k:np.asarray(v,np.float64) for k,v in plain.items()})
np.savez('/work/answer.npz',**{k:np.asarray(v,np.float64) for k,v in hybrid.items()})
np.savez('/work/head_design.npz',Kpre=Kpre,Khead=Khead,bhead=bhead,
         m6pool=m6pool,attn_shift=attn_shift,head_slope=slope,
         D32=D32,D48=D48,DC=DC)
print('head 32/48 coefficient errors',st32['relative_error'],st48['relative_error'])
print('hinge dictionary coefficient error',stC['relative_error'])
print('query correction range',np.round(np.quantile(attn_shift,[0,.1,.5,.9,1]),3))
print('head slope range',np.round(np.quantile(slope,[0,.1,.5,.9,1]),3))
print('output-weight norms: main / hinge',np.linalg.norm(V@D32),np.linalg.norm(J2@DC))
print('submission tensor shapes and counts')
for k,v in hybrid.items(): print(k,v.shape,v.dtype,v.size)
print('total',sum(v.size for v in hybrid.values()))
