# WHY: Check robustness of weight-based texture contrasts and cycle-pair geometry, without behavioral examples.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
F=np.asarray(W["conv1_w"])
P=np.sum(abs(np.fft.fft2(F,s=(64,64),axes=(-2,-1)))**2,axis=1)
freq=np.fft.fftfreq(64); yy,xx=np.meshgrid(freq,freq,indexing="ij"); r=np.hypot(xx,yy)
norm=np.linalg.norm(F.reshape(32,-1),axis=1)
low=P[:,r<.1].mean(axis=1)/norm
fine=P[:,(r>=.2)&(r<.45)].mean(axis=1)/norm
texture=fine-low
pairs=[(0,4),(1,2),(3,7),(5,6)]
collections=[np.load("/work/reverse_directions.npz"),np.load("/work/algebraic_directions.npz")]
contrasts=[]
for coll in collections:
    for name in coll.files:
        if name in ["positive_edges","positive_reverse","normalized_reverse"] or "spectral_-1" in name:continue
        D=coll[name];D=D/np.linalg.norm(D,axis=1,keepdims=True)
        scores=D@texture
        c=np.array([scores[i]-scores[j] for i,j in pairs])
        contrasts.append(c)
        print(name,"pair fine-minus-coarse contrasts",c)
contrasts=np.array(contrasts)
print("Fraction of contrast signs supporting own/swap/own/own:",
      np.mean(contrasts*np.array([-1,-1,1,1])>0,axis=0))
# Bootstrap columns of the head weight products, not examples or activations.
import itertools
cats=[0,1,3,5]; dogs=[2,4,6,7]
matchings=list(itertools.permutations(dogs))
A=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
A=A-A.mean(axis=0)
rng=np.random.default_rng(589)
counts=np.zeros(len(matchings),int)
for _ in range(2000):
    X=A[:,rng.integers(0,A.shape[1],A.shape[1])]
    C=X@X.T
    C/=np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
    scores=[sum(C[c,d] for c,d in zip(cats,p)) for p in matchings]
    counts[int(np.argmax(scores))]+=1
print("Head-column bootstrap pair matchings (not confidence on photos):")
for k in np.argsort(counts)[-6:][::-1]:
    print(counts[k],list(zip(cats,matchings[k])))
