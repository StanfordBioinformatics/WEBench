# WHY: Enforce exact preservation of the source's leading weight singular direction and affine term while compressing the remainder.
from pathlib import Path
import numpy as np,math,time
from scipy.optimize import minimize
z0=np.load('/work/tensor_setup_sensitive.npz')
plain=np.load('/work/tensor_setup.npz')
data={k:z0[k] for k in z0.files};data['G']=plain['G']
np.savez('/work/tensor_setup_protected.npz',**data)
code=Path('/work/tensor_optimizer.py').read_text()
code=code.replace("'/work/tensor_setup.npz'","'/work/tensor_setup_protected.npz'").replace('degree=6','degree=8')
env={};exec(compile(code,'protected_coefficient_objective','exec'),env)
z=env['z']
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
Z=z['Z'];g=z['g'];L=z['L'];N=z['N']
M=Z.T@(g[:,None]*w['l0_mlp_in_w'])
U0,sv,Vt=np.linalg.svd(M,full_matrices=False)
u0=U0[:,0];Zp=U0[:,1:];b0=sv[0]*Vt[0]
mc=z['mz']@Z
eta=w['l0_ln2_b']@w['l0_mlp_in_w']+w['l0_mlp_in_b']
Cr=(L@Zp).T@(L@Zp)
e,v=np.linalg.eigh(Cr)
Lr=(v*np.sqrt(e))@v.T
Lri=(v/np.sqrt(e))@v.T
Nr=Lr@Zp.T@M
G=env['G'];S=env['S'];fs=env['fs'];RR=np.zeros_like(G);power=np.ones_like(S)
for k in range(8):
    if k:power=power*S/k
    RR+=G*power*np.outer(fs[k+1],fs[k+1])
e,ur=np.linalg.eigh(Nr@RR@Nr.T);ur=ur[:,-19:][:,::-1]
ar=Lri@ur;br=ur.T@Nr
cut=126*19
def assemble(x):
    ar=x[:cut].reshape(126,19);br=x[cut:].reshape(19,512)
    Ug=np.column_stack([u0,Zp@ar])
    Bg=np.vstack([b0,br])
    aa=eta+(mc@Ug)@Bg
    full=np.concatenate([(L@Ug).ravel(),Bg.ravel(),aa])
    return ar,br,Ug,Bg,full
def obj(x,detail=False):
    ar,br,Ug,Bg,full=assemble(x)
    if detail:return env['objective'](full,True)
    val,gr=env['objective'](full)
    gu,gb,ga=env['unpack'](gr)
    gug=L.T@gu+np.outer(mc,Bg@ga)
    gar=Zp.T@gug[:,1:]
    gbr=gb[1:]+np.outer(Ug[:,1:].T@mc,ga)
    return val,np.concatenate([gar.ravel(),gbr.ravel()])
x=np.concatenate([ar.ravel(),br.ravel()])
print('protected initial weight objective',obj(x,True),'singular gap',sv[0]/sv[1],flush=True)
f,grad=obj(x)
for k in [0,1500,len(x)-1]:
    xx=x.copy();yy=x.copy();xx[k]+=1e-6;yy[k]-=1e-6
    fd=(obj(xx)[0]-obj(yy)[0])/2e-6
    print('constrained gradient check',k,fd,grad[k])
start=time.time();count=[0]
def cb(x):
    count[0]+=1
    if count[0]%150==0:print('iteration',count[0],obj(x,True),'seconds',time.time()-start,flush=True)
res=minimize(obj,x,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':700,'maxcor':30,'ftol':2e-12,'gtol':2e-6,'maxls':30})
ar,br,Ug,Bg,full=assemble(res.x)
A=(Z@Ug)/g[:,None];B=Bg
b=w['l0_mlp_in_b']+w['l0_ln2_b']@(w['l0_mlp_in_w']-A@B)
np.savez('/work/tensor_protected.npz',A=A,B=B,b_in=b)
np.savez('/work/answer.npz',A=A,B=B,b_in=b)
np.save('/work/protected_parameters.npy',res.x)
print(res.message,'final weight objective',obj(res.x,True))
print('protected-direction residual',np.linalg.norm(u0@(Z.T@(g[:,None]*(A@B))-M)))
print('affine identity residual',np.linalg.norm(w['l0_ln2_b']@(A@B)+b-eta))
