# WHY: Write design.py in small verified pieces and check syntax incrementally, to eliminate transcription corruption. Piece 1: header, camera, taps.
piece1 = r'''
import numpy as np
d = np.load('/work/_public.npz')
M=np.asarray(d['cam_mix'],float); G=float(d['cam_gain'][0]); gam=np.asarray(d['cam_gamma'],float); blur=np.asarray(d['cam_blur'],float); nz=np.asarray(d['cam_noise'],float)
K=M*G; Kinv=np.linalg.inv(K)
S=np.asarray(d['conv1_w'],float).reshape(32,45); Sb=np.asarray(d['conv1_b'],float)
base={k:np.asarray(d[k],float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','run4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def blur1d(x,k):
    n,H,W=x.shape
    xp=np.pad(x,((0,0),(5,5),(0,0)),mode='raw'); o=np.zeros_like(x)
    for t in range(-5,6): o+=k[t+5]*xp[:,5+t:5+t+H,:]
    xp=np.pad(o,((0,0),(0,0),(5,5)),mode='reflect'); o2=np.zeros_like(x)
    for t in range(-5,6): o2+=k[t+5]*xp[:,:,5+t:5+t+W]
    return o2
def camera(p,rng,noise=True):
    b=np.stack([blur1d(p[:,c],blur) for c in range(3)],1)
    u=0.5+np.einsum('cd,nchw->ndhw',K,b-0.5)
    if noise:
        e=rng.standard_normal(u.shape)
        v=np.clip(u+e*np.sqrt(nz[0]**2+nz[1]**2*u),0,1)
    else:
        v=np.zeros_like(u); np.clip(u,0,1,out=v)
    return 0.5*(2*v)**gam[None,:,None,None], u, b
def taps_of(imgs):
    xp=np.pad(imgs,((0,0),(0,0),(1,1),(2,2)))
    rows=[]
    for c in range(3):
        for u1 in range(0,3):
            for v1 in range(0,5):
                arr=xp[:,c,u1:u1+63:2,v1:v1+63:2]
                rows.append(arr.reshape(1,-1))
    rows.append(np.ones((1,imgs.shape[0]*1024)))
    return np.concatenate(rows,0)
'''
open('/work/design.py','w').write(piece1)
compile(piece1,'design.py','exec')
print('piece1 syntax OK')
