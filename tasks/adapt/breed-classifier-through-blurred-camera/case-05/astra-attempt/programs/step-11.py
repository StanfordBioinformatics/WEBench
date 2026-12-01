# WHY: Derive a small, constrained conv2 correction by matching weight-tensor products only.
# The trust bound limits changes where the intervening ReLU makes linear kernel composition approximate.
import numpy as np
from scipy.ndimage import convolve1d
z=np.load("/work/source_arrays.npz")
m=np.load("/work/refined_metrics.npz")
cand=np.load("/work/first_layer_candidate.npz")
w=z["conv1_w"]; wp=cand["conv1_w"]
N=64
C=convolve1d(np.eye(N),z["cam_blur"],axis=0,mode="mirror")
def paths(second_offsets,first_offsets):
    A=np.zeros((len(second_offsets),len(first_offsets),16,N))
    for a,s in enumerate(second_offsets):
        mid=2*np.arange(16)+s
        for t,d in enumerate(first_offsets):
            pos=2*mid+d
            ok=(mid>=0)&(mid<32)&(pos>=0)&(pos<N)
            A[a,t,np.where(ok)[0],pos[ok]]=1
    return A
Ah=paths(np.arange(-2,3),np.arange(-1,2))
Aw=paths(np.arange(-1,2),np.arange(-2,3))
Bh=Ah@C; Bw=Aw@C
d=np.arange(N)[:,None]-np.arange(N)[None,:]
color=m["color"]
G=np.zeros((32,15,15)); H=G.copy(); O=G.copy()
for ell,weight in zip(m["scales"],m["scale_weights"]):
    R=np.exp(-.5*(d/ell)**2)
    def gram(A,B):
        return np.einsum("atpi,ij,bupj->atbu",A,R,B,optimize=True)/16
    def combine(u,v,gh,gw):
        return np.einsum("ictu,idvw,cd,atAv,buBw->iabAB",
                         u,v,color,gh,gw,optimize=True).reshape(32,15,15)
    G+=weight*combine(wp,wp,gram(Bh,Bh),gram(Bw,Bw))
    H+=weight*combine(wp,w,gram(Bh,Ah),gram(Bw,Aw))
    O+=weight*combine(w,w,gram(Ah,Ah),gram(Aw,Aw))
L=np.array([np.outer(a,b).ravel()
            for a in [np.ones(5),np.array([0,0,1,1,1]),np.array([1,1,1,1,0])]
            for b in [np.ones(3),np.array([0,1,1])]])
v=z["conv2_w"].reshape(64,32,15)
adapted=v.copy()
scales=[]
for i in range(32):
    ridge=.1*np.trace(G[i])/15
    A=G[i]+ridge*np.eye(15)
    T=np.linalg.solve(A,H[i]+ridge*np.eye(15))
    D=np.linalg.solve(A,L.T)
    T+=D@np.linalg.solve(L@D,L-L@T)
    proposed=v[:,i]@T.T
    delta=proposed-v[:,i]
    fraction=min(1.,.1*np.linalg.norm(v[:,i])/max(np.linalg.norm(delta),1e-30))
    adapted[:,i]+=fraction*delta
    scales.append(fraction)
def energy(a,M,b):
    return np.einsum("oip,ipq,oiq->",a,M,b,optimize=True)
source=energy(v,O,v)
before=energy(v,G,v)-2*energy(v,H,v)+source
after=energy(adapted,G,adapted)-2*energy(adapted,H,v)+source
print("Kernel-product relative error, before/after:",before/source,after/source)
print("Conv2 relative change:",np.linalg.norm(adapted-v)/np.linalg.norm(v))
print("Conv2 constant-boundary residual:",np.max(np.abs((adapted-v)@L.T)))
print("Trust-step fractions:",scales)
out={k:np.array(cand[k],dtype=np.float64) for k in cand.files}
out["conv2_w"]=adapted.reshape(64,32,5,3)
np.savez("/work/two_layer_candidate.npz",**out)
np.savez("/work/answer.npz",**out)
np.savez("/work/refined_path_metrics.npz",G=G,H=H,O=O,L=L,
         conv2_original=v,conv2_adapted=adapted,trust_fractions=scales)
