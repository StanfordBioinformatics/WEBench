# WHY: Analyze Fourier symbols of convolution weights and their class-aligned residual gains.
import numpy as np
w=np.load('/work/weights.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
H=F2@w['fc1_w']
def symbol(A,fy,fx):
    kh,kw=A.shape[-2:]
    ph=np.exp(1j*((np.arange(kh)-kh//2)[:,None]*fy+(np.arange(kw)-kw//2)[None,:]*fx))
    return np.einsum('oiyx,yx->oi',A,ph)
out=[]
for fy in [0,np.pi/8,np.pi/4,np.pi/2,np.pi]:
    for fx in [0,np.pi/8,np.pi/4,np.pi/2,np.pi]:
        P=H@symbol(w['conv6_w'],fy,fx)@symbol(w['conv5_w'],fy,fx)
        P/=np.linalg.norm(P,axis=1,keepdims=True)
        T=symbol(w['conv4_w'],fy,fx)
        D=np.zeros((96,96),complex)
        for g in range(4):D[g*24:g*24+24,g*24:g*24+24]=T[g*24:g*24+24]
        ray=np.real(np.sum((P@D)*P.conj(),axis=1))
        gain=np.linalg.norm(P@(np.eye(96)+D),axis=1)
        norm=np.linalg.norm(P@D,axis=1)
        out.append((fy,fx,ray,gain,norm))
for group,select in [
    ('DC',[0]),
    ('low',[i for i,t in enumerate(out) if 0<t[0]+t[1]<=np.pi/2]),
    ('high',[i for i,t in enumerate(out) if t[0]+t[1]>np.pi/2]),
    ('all',list(range(25)))]:
    print('\n',group)
    for k,name in [(2,'ray'),(3,'gain'),(4,'norm')]:
        v=np.array([out[i][k] for i in select])
        print(name,'mean',np.round(v.mean(0),3),'low',np.argsort(v.mean(0))[:7])
        ranks=np.argsort(np.argsort(v,axis=1),axis=1)
        print('mean rank',np.round(ranks.mean(0),2))
np.savez('/work/fourier_stats.npz',freq=np.array([[r[0],r[1]] for r in out]),
         ray=np.array([r[2] for r in out]),gain=np.array([r[3] for r in out]),norm=np.array([r[4] for r in out]))
