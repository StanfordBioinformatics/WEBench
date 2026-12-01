# WHY: Write the final weight-only construction, verify its schema in Python,
# and bound arithmetic magnitudes over the entire stated input box without
# executing the network on any particular input.
import numpy as np, sys, json
from pathlib import Path
sys.path.insert(0,'/work')
from weight_design import merge, spatial_metric
head_code=r'''
import numpy as np
from weight_design import merge, spatial_metric
W=np.load('/work/source_weights.npz'); F=np.load('/work/front.npz')
L=np.load('/work/late_factors.npz'); D=np.load('/work/spatial_decoder.npz')
S=W['subset'].astype(int)
V=W['fc2_w'][S].copy(); V-=V.mean(0)
v_b=W['fc2_b'][S].copy(); v_b-=v_b.mean()
D5=D['D5']
P65=np.zeros((128,128,8,8))
for ky in range(7):
    for y in range(8):
        yi=y+ky-3
        if 0<=yi<8:
            P65[:,:,yi,:]+=W['conv6_w'][:,:,ky,0][:,:,None]/64
P64=np.zeros((128,16,8,8))
for iy in range(3):
    dy=iy-1
    ys=np.arange(max(0,-dy),min(8,8-dy)); yt=ys+dy
    for ix in range(9):
        dx=ix-4
        xs=np.arange(max(0,-dx),min(8,8-dx)); xt=xs+dx
        if len(ys) and len(xs):
            P64[:,:,yt[:,None],xt[None,:]]+=np.einsum(
                'oiyx,ir->oryx',P65[:,:,ys[:,None],xs[None,:]],
                D5[:,:,iy,ix],optimize=True)
Kpre=P64.reshape(128,1024)
m6=L['normoffset6'].copy(); G6=L['G6']
sd=np.sqrt(np.maximum(np.diag(G6),1e-12)); R=G6/(sd[:,None]*sd[None,:])
Grect=(.5-1/(2*np.pi))*sd[:,None]*sd[None,:]*(.7*R+.3*R*R)
attn_shift=np.clip(.25*(Grect@W['attn_q']),-.35*m6,.5*m6)
m6pool=m6+attn_shift
Khead=W['fc1_w']@(.5*Kpre)
head_center=W['fc1_b']+W['fc1_w']@m6pool
bhead=head_center-Khead.sum(1)
metric=np.kron(D['C4'],spatial_metric([(y,x) for y in range(8) for x in range(8)]))
H,bH,DH,_,stH=merge(Khead,bhead,np.ones(128),32,metric,(V*V).sum(0),
                    seeds=72,input_center=np.ones(1024))
tau6=L['tau6']; threshold=2*np.maximum(m6pool-.5*tau6,.05)
hinge_K=np.r_[Kpre,-Kpre]
hinge_center=np.r_[tau6-threshold,-tau6-threshold]
hinge_b=hinge_center-hinge_K.sum(1)
head_var=np.einsum('oi,ij,oj->o',Khead,metric,Khead,optimize=True)
slope=.5+.5*head_center/np.sqrt(head_center**2+np.maximum(head_var,1e-12))
J=.5*((V*slope[None,:])@W['fc1_w']); J2=np.c_[J,J]
HC,bC,DC,_,stC=merge(hinge_K,hinge_b,np.ones(256),16,metric,(J2*J2).sum(0),
                     seeds=72,input_center=np.ones(1024),bias_metric=.3)
answer={k:F[k].astype(np.float64) for k in
        ['c1_w','c1_b','c2_w','c2_b','c3_w','c3_b']}
answer.update(c4_w=D['k4'][:,:,None,None],c4_b=D['b4'],
              f1_w=np.r_[H,HC],f1_b=np.r_[bH,bC],
              f2_w=np.c_[V@DH,J2@DC],f2_b=v_b)
np.savez('/work/answer.npz',**{k:np.asarray(v,np.float64) for k,v in answer.items()})
np.savez('/work/head_design.npz',Kpre=Kpre,Khead=Khead,bhead=bhead,
         m6pool=m6pool,attn_shift=attn_shift,head_slope=slope,DH=DH,DC=DC)
print('final head coefficient errors: main / hinges',
      stH['relative_error'],stC['relative_error'])
'''
Path('/work/build_head.py').write_text(head_code)
exec(compile(head_code,'build_head.py','exec'))
A=np.load('/work/answer.npz')
shapes={'c1_w':(16,3,3,3),'c1_b':(16,),
        'c2_w':(32,16,3,3),'c2_b':(32,),
        'c3_w':(48,32,3,3),'c3_b':(48,),
        'c4_w':(16,48,1,1),'c4_b':(16,),
        'f1_w':(48,1024),'f1_b':(48,),
        'f2_w':(10,48),'f2_b':(10,)}
assert set(A.files)==set(shapes)
for k,shape in shapes.items():
    assert A[k].shape==shape and A[k].dtype==np.float64
    assert np.isfinite(A[k]).all()
assert sum(A[k].size for k in A.files)==69434
# Triangle-inequality magnitude bounds include every possible zero-padding case.
# Inflation covers float32 coefficient rounding and accumulation error.
u=np.full(3,100.0)
bounds={}
for l in range(1,5):
    k=A[f'c{l}_w'].astype(np.float32).astype(np.float64)
    b=A[f'c{l}_b'].astype(np.float32).astype(np.float64)
    u=(np.einsum('oiyx,i->o',np.abs(k),u)+np.abs(b))*1.001
    bounds[f'c{l}']=float(u.max())
u=np.repeat(u,64)
for name in ['f1','f2']:
    k=A[name+'_w'].astype(np.float32).astype(np.float64)
    b=A[name+'_b'].astype(np.float32).astype(np.float64)
    u=(np.abs(k)@u+np.abs(b))*1.001
    bounds[name]=float(u.max())
assert max(bounds.values())<1e30
Path('/work/construction_report.json').write_text(json.dumps({
    'method':'weight-only projections, positive factorizations, analytic layer surrogates',
    'execute_passes_used':0,
    'photo_agreement_measured':False,
    'count':69434,
    'magnitude_bounds_abs_input_le_100':bounds
},indent=2))
print('schema and finite-parameter assertions passed')
print('conservative float32 magnitude bounds',bounds)
print('file bytes',Path('/work/answer.npz').stat().st_size)
