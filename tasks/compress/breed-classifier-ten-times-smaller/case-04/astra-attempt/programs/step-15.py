# WHY: Construct a common spatial coefficient embedding for full teacher kernels
# and target kernels, then extend the joint tensor objective to that full support.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
text=open('/work/export_joint_state.py').read()
prefix=text.split("STATE={}\nOUT={}")[0]
ns={}
exec(compile(prefix,'full_coefficient_metric_definitions','exec'),ns)
ST=np.load('/work/joint_weight_state.npz')
state={}
TP=ns['TP']; POS=ns['POS'];full=ns['full'];ps=ns['ps']
for l in range(1,7):
    if l==1:
        pos=ps(range(-2,4),range(-2,4))
        w=np.zeros((32,3,36))
        for k,(y,x) in enumerate(pos.astype(int)):
            if -1<=y<=1 and -2<=x<=2:
                w[:,:,k]=ns['Z']['conv1_w'][:,:,y+1,x+2]
        basis=np.zeros((9,36))
        for j,(y,x) in enumerate(TP.astype(int)):
            for k,(yy,xx) in enumerate(pos.astype(int)):
                if yy in [2*y,2*y+1] and xx in [2*x,2*x+1]:
                    basis[j,k]=.25
        d2=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
        R=sum(a*np.exp(-d2/(2*s*s)) for a,s in [(.1,.7),(.3,2.),(.6,5.)])
        t=2*np.arange(32)
        vy=((t[None,:]+pos[:,0,None]>=0)&(t[None,:]+pos[:,0,None]<64)).astype(float)
        vx=((t[None,:]+pos[:,1,None]>=0)&(t[None,:]+pos[:,1,None]<64)).astype(float)
        R*=((vy@vy.T)/32)*((vx@vx.T)/32)
    else:
        raw=full(l)
        p=POS[l]
        w0=raw.reshape(raw.shape[0],raw.shape[1],-1)
        if l==4:
            p=ps(range(-2,4),range(-2,4))
            a=np.zeros((96,96,6,6))
            for y in range(3):
                for x in range(3):
                    for dy in range(2):
                        for dx in range(2):
                            a[:,:,2*y+dy,2*x+dx]+=raw[:,:,y,x]*1.25/4
            w0=a.reshape(96,96,-1)
        elif l==6:
            p=ps(range(-3,5),[0,1])
            a=np.zeros((128,128,8,2))
            for y in range(7):
                for dy in range(2):
                    for dx in range(2):
                        a[:,:,y+dy,dx]+=raw[:,:,y,0]/4
            w0=a.reshape(128,128,-1)
        pos=np.array(sorted(set(map(tuple,p.astype(int)))|set(map(tuple,TP.astype(int)))),float)
        lookup={tuple(q.astype(int)):i for i,q in enumerate(pos)}
        w=np.zeros((len(w0),w0.shape[1],len(pos)))
        for j,q in enumerate(p):w[:,:,lookup[tuple(q.astype(int))]]=w0[:,:,j]
        basis=np.zeros((9,len(pos)))
        for j,q in enumerate(TP):basis[j,lookup[tuple(q.astype(int))]]=1
        h,n,stride={2:(32,16,2),3:(16,16,1),4:(16,8,2),5:(8,8,1),6:(8,4,2)}[l]
        ell=ns['ELL'][l]*(2 if l==4 else 1)
        R=ns['gridmetric'](pos,pos,ell,h,n,stride)
    LU=ns['chol'](R)
    LR=ns['chol'](ST[f'R{l}'])
    state[f'Tsp{l}']=w@LU
    state[f'U{l}']=np.linalg.solve(LR,basis@LU)
    print('layer',l,'full spatial coefficient dimension',len(pos))
np.savez('/work/full_weight_embedding.npz',**state)

code=open('/work/joint_refine.py').read()
code=code.replace("NET=np.load('/work/joint_initial.npz')",
                  "NET=np.load('/work/joint_initial.npz')\nFULL=np.load('/work/full_weight_embedding.npz')")
code=code.replace("Tsp=ST[f'T{l}']@Lr","Tsp=FULL[f'Tsp{l}']\n    embed=FULL[f'U{l}']")
code=code.replace("add('X1',X0)\n        lcorr=Lc",
                  "add('X1',X0)\n        X0=(X0.reshape(16,3,9)@embed).reshape(16,-1)\n        lcorr=Lc")
old="X0=np.einsum('ois,ij->ojs',J[:,:,None]*V[None,:,:],lcorr,optimize=True).reshape(nc,-1)"
new="X0=np.einsum('ois,ij->ojs',J[:,:,None]*(V@embed)[None,:,:],lcorr,optimize=True).reshape(nc,-1)"
assert old in code
code=code.replace(old,new)
code=code.replace("LAY[l]=dict(C=C,R=R,H=H,h=h,Lc=Lc,Lr=Lr,lcorr=lcorr,Tsp=Tsp,",
                  "LAY[l]=dict(C=C,R=R,H=H,h=h,Lc=Lc,Lr=Lr,lcorr=lcorr,Tsp=Tsp,embed=embed,")
code=code.replace("if l==1: X=v['X1']",
                  "if l==1: X=(v['X1'].reshape(nc,d['Lc'].shape[0],9)@d['embed']).reshape(nc,-1)")
code=code.replace("J=v[f'J{l}'];V=v[f'V{l}']",
                  "J=v[f'J{l}'];V=v[f'V{l}']@d['embed']")
code=code.replace("gf3=gF.reshape(nr,d['Lc'].shape[0],9)",
                  "gf3=gF.reshape(nr,d['Lc'].shape[0],d['Tsp'].shape[2])")
code=code.replace("grad['X1']+=gX",
                  "grad['X1']+=(gX.reshape(nc,d['Lc'].shape[0],-1)@d['embed'].T).reshape(nc,-1)")
code=code.replace("gx3=gX.reshape(nc,d['Lc'].shape[0],9)",
                  "gx3=gX.reshape(nc,d['Lc'].shape[0],d['Tsp'].shape[2])")
code=code.replace("grad[f'V{l}']+=np.sum(unmix*J[:,:,None],axis=0)",
                  "grad[f'V{l}']+=np.sum(unmix*J[:,:,None],axis=0)@d['embed'].T")
open('/work/joint_refine_full.py','w').write(code)
ns2={}
exec(compile(code,'/work/joint_refine_full.py','exec'),ns2)
fun=ns2['coefficient_objective']
for label,theta in [('initial',ns2['THETA0']),
                    ('projected_joint',np.load('/work/joint_theta_final.npy'))]:
    v,g,r=fun(theta,True)
    print(label,'full-support tensor objective',v,
          'linear terms',np.round([x['linear'] for x in r],4))
theta=np.load('/work/joint_theta_final.npy')
v,g,r=fun(theta,True)
for key in ['X1','B2','J3','V4','V6']:
    sl=ns2['SLICES'][key]; i=sl.start+int(np.argmax(np.abs(g[sl])))
    h=1e-5
    a=theta.copy();b=theta.copy();a[i]+=h;b[i]-=h
    fd=(fun(a)[0]-fun(b)[0])/(2*h)
    print(key,'gradient error',float(abs(g[i]-fd)/(1+abs(fd))))
