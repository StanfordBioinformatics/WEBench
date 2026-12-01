# WHY: Check the spectrum and contrast alignments of the fc1 incoming-row geometry, with spatially summed and flattened conv6 metrics.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
A=W['fc2_w']; A=A-A.mean(axis=0)
B=W['fc1_w']; C=W['conv6_w']
s,t=W['redirect'].astype(int).T; D=(A[s]-A[t])/2
def normgram(k):
    d=np.sqrt(k.diagonal());return k/d[:,None]/d
def summarize(G):
    G=G/(np.trace(G)/len(G))
    diag=np.sqrt(G.diagonal())
    c=(D@G)/np.sqrt((D@G@D.T).diagonal())[:,None]/diag
    r=np.sqrt((D@G@D.T).diagonal())
    print("contr. norms",r)
    print("c^2 sum",np.sum(c**2,axis=1))
    print("max |c|",abs(c).max(1))
    print("avg shape",np.quantile(diag,[0,.1,.5,.9,1]))
    print("gram participation",np.trace(G)**2/(G*G).sum())
    print("first 15 eigvals",np.linalg.eigvalsh(G)[::-1][:15])
for mode in ["identity", "fc1", "fc1_conv6", "fc1_conv6sum", "blend"]:
    S=C.sum(axis=(2,3)); C0=C.reshape(128,-1)
    g6=normgram(C0@C0.T); gs=normgram(S@S.T)
    g={'identity':np.eye(128),'fc1':B@B.T,'fc1_conv6':B@g6@B.T,'fc1_conv6sum':B@gs@B.T,
       'blend':B@(.4*np.eye(128)+.3*g6+.3*gs)@B.T}[mode]
    print(mode);summarize(g)
