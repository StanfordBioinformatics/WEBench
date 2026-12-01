# WHY: Change only the coefficient-space metric used for merging: translate
# affine coefficients to the weight-derived channel gauges before decomposition.
import numpy as np, sys
from pathlib import Path
p=Path('/work/weight_design.py')
s=p.read_text()
s=s.replace('importance=None,seeds=32):','importance=None,seeds=32,input_center=None):')
s=s.replace('A=np.c_[K.reshape(n,-1),b]/means[:,None]',
'''center=np.zeros(K[0].size) if input_center is None else np.asarray(input_center).reshape(-1)
    bc=b+K.reshape(n,-1)@center
    A=np.c_[K.reshape(n,-1),bc]/means[:,None]''')
s=s.replace('bias=prototypes[:,-1]','bias=prototypes[:,-1]-raw.reshape(r,-1)@center')
s+=r'''

def conv_center(channels,kh,kw,n,stride=1,dilation=1):
    out=(n+2*(kh//2)-dilation*(kh-1)-1)//stride+1
    ys=np.arange(out)*stride
    xs=np.arange((n+2*(kw//2)-dilation*(kw-1)-1)//stride+1)*stride
    ym=np.array([np.mean((ys+(i-kh//2)*dilation>=0)&
                         (ys+(i-kh//2)*dilation<n)) for i in range(kh)])
    xm=np.array([np.mean((xs+(i-kw//2)*dilation>=0)&
                         (xs+(i-kw//2)*dilation<n)) for i in range(kw)])
    return np.broadcast_to(ym[:,None]*xm[None,:],(channels,kh,kw)).copy()
'''
p.write_text(s)
p=Path('/work/build_front.py')
s=p.read_text()
s=s.replace('np.kron(C1,Csp),importance[2])',
            'np.kron(C1,Csp),importance[2],input_center=conv_center(16,3,3,32,2))')
s=s.replace('np.kron(C2,Csp),importance[3])',
            'np.kron(C2,Csp),importance[3],input_center=conv_center(32,3,3,16,2))')
p.write_text(s)
sys.path.insert(0,'/work')
exec(compile(s,'build_front.py','exec'))
late_code=r'''
import numpy as np
from weight_design import *
W=np.load('/work/source_weights.npz'); M=np.load('/work/channel_gauges.npz')
F=np.load('/work/front.npz'); D3=F['D3']; C3=F['C3']
R4=expand_group(W['conv4_w'])
R4[:,:,1,1]+=np.eye(96); R4*=.8
R4=np.einsum('oiyx,ir->oryx',R4,D3)
K54=np.zeros((128,48,3,9))
for x5 in range(7):
    for y4 in range(3):
        for x4 in range(3):
            K54[:,:,y4,x5+x4]+=W['conv5_w'][:,:,0,x5]@R4[:,:,y4,x4]
coords=[(y,x) for y in [-1,0,1] for x in range(-4,5)]
Cs=spatial_metric(coords)
Af=K54.reshape(128,48,27)
AG=np.einsum('oip,ij,pq->ojq',Af,C3,Cs,optimize=True)
G5=AG.reshape(128,-1)@Af.reshape(128,-1).T
tau5=valid_sum(W['conv5_w'],8)@M['m4']+W['conv5_b']
targetscale=np.sqrt(2*np.pi)*np.maximum(M['m5']-.5*tau5,.08)
eq=np.clip(targetscale/np.sqrt(np.maximum(np.diag(G5),1e-12)),.65,1.6)
K54*=eq[:,None,None,None]
Af=K54.reshape(128,48,27)
AG=np.einsum('oip,ij,pq->ojq',Af,C3,Cs,optimize=True)
G5=AG.reshape(128,-1)@Af.reshape(128,-1).T
Kdc=valid_sum(K54,8)
e_dc=np.einsum('oi,ij,oj->o',Kdc,C3,Kdc)
gain=np.clip(np.sqrt(np.diag(G5)/np.maximum(e_dc,1e-12)),.5,1.6)
Kdc*=gain[:,None]
bdc=tau5-Kdc.sum(1)
k4,b4,Ddc,C4,st=merge(Kdc,bdc,M['m5'],16,C3,F['imp5'],
                      seeds=80,input_center=np.ones(48))
R=G5/np.sqrt(np.diag(G5)[:,None]*np.diag(G5)[None,:])
C5=(np.pi-1)*M['m5'][:,None]*M['m5'][None,:]*(.7*R+.3*R*R)
Cs6=spatial_metric([(y,0) for y in range(-3,4)])
A6=W['conv6_w'][:,:,:,0]
G6=np.einsum('oip,ij,pq,rjq->or',A6,C5,Cs6,A6,optimize=True)
tau6=valid_sum(W['conv6_w'],8)@M['m5']+W['conv6_b']
normoffset6=np.sqrt(np.maximum(np.diag(G6),1e-12))/np.sqrt(2*np.pi)+.5*tau6
np.savez('/work/late_factors.npz',K54=K54,k4=k4,b4=b4,Ddc=Ddc,C4=C4,
         C5=C5,G6=G6,tau5=tau5,tau6=tau6,normoffset6=normoffset6)
print('centered c4 merge error',st['relative_error'])
print('conv6 affine-offset quantiles',np.round(np.quantile(normoffset6,[0,.1,.5,.9,1]),3))
'''
Path('/work/build_late.py').write_text(late_code)
exec(compile(late_code,'build_late.py','exec'))
