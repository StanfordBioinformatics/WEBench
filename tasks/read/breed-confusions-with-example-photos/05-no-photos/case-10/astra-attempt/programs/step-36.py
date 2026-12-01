# WHY: Descriptively summarize saved EXECUTE outputs from the fixed probes; no network execution or fitting.
import numpy as np
from scipy.special import softmax
parts=[]
for p in range(1,33):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved result keys:",z.files)
    key=next(k for k in z.files if "outputs" in k)
    a=np.asarray(z[key])
    parts.append(a.reshape(16,8))
L=np.concatenate(parts).reshape(64,8,8)
P=softmax(L,axis=-1)
np.savez("/work/probe_summary.npz",logits=L,probabilities=P)
print("Mean softmax, rows = drawn breeds, columns = units:\n",np.round(P.mean(0),4))
print("Mean logits:\n",np.round(L.mean(0),3))
print("Argmax counts:")
for j in range(8):
    print(j,np.bincount(P[:,j].argmax(1),minlength=8))
for quad in [[0,3,5,6],[1,2,4,7]]:
    Q=softmax(L[:,:,quad],axis=-1)
    print("Probabilities conditional on units",quad, "\n",np.round(Q[:,quad].mean(0),3))
print("Mean logits by framing (each includes all coat palettes):")
for framing in range(4):
    print("framing",framing,"\n",np.round(L[framing::4].mean(0),2))
print("Mean cat-unit logits for the Ragdoll point-pattern variants vs bicolour variants:")
point=np.array([(v//4)%3==2 for v in range(64)])
for mask,name in [(point,"point-pattern"),(~point,"bicolour")]:
    print(name,"all cat drawings, cat units [0,3,5,6]\n",
          np.round(L[mask][:,[0,3,5,6]][:,:,[0,3,5,6]].mean(0),3))
print("Dog contrast logit(1)-logit(7), by drawn breed and framing:")
D=L[:,:,1]-L[:,:,7]
print(np.round(np.stack([D[f::4].mean(0) for f in range(4)]),3))
print("Overall contrast mean:",np.round(D.mean(0),3))
