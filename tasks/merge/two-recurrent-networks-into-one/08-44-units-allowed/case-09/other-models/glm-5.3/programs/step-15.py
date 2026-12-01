# WHY: Build merged GRU v1 (same as previous block, placeholder line removed):
# joint backbone linearization -> empirical balanced truncation to 14 units -> GRU assembly.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
d1 = np.load("/work/pass_1.npz")
H=64
def parse(src):
    Wih,Whh,bih,bhh,V = D[f"{src}_W_ih"],D[f"{src}_W_hh"],D[f"{src}_b_ih"],D[f"{src}_b_hh"],D[f"{src}_V"]
    core = np.where(np.linalg.norm(Wih[:H],axis=1)>0)[0]
    bb = np.where(np.linalg.norm(Wih[:H],axis=1)==0)[0]
    G = Whh[2*H:][np.ix_(bb,bb)]
    M = 0.25*G + 0.5*np.eye(len(bb))
    B = 0.5*Wih[2*H:][bb]
    dcon = 0.5*bih[2*H:][bb] + 0.25*bhh[2*H:][bb]
    C = np.vstack([Whh[:H][np.ix_(core,bb)],Whh[H:2*H][np.ix_(core,bb)],Whh[2*H:][np.ix_(core,bb)],V[:,bb]])
    return core,bb,M,B,dcon,C
(coreA,bbA,MA,BA,dA,CA),(coreB,bbB,MB,BB2,dB,CB) = parse("A"),parse("B")
nA,nB=len(bbA),len(bbB); n=nA+nB
M=np.block([[MA,np.zeros((nA,nB))],[np.zeros((nB,nA)),MB]])
Bm=np.vstack([BA,BB2]); dc=np.concatenate([dA,dB])
C=np.block([[CA,np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])),CB]])
zA=d1["A__state"][:,:,bbA].reshape(-1,nA); zB=d1["B__state"][:,:,bbB].reshape(-1,nB)
Z=np.hstack([zA,zB]); N=Z.shape[0]
S=(Z.T@Z)/N; S=(S+S.T)/2
ev=np.linalg.eigvalsh(S); print("empirical S eig: max %.3e min %.3e"%(ev.max(),ev.min()))
ChTC = C.T@C
Sh=(np.linalg.eigh(S)[1]@np.diag(np.clip(np.linalg.eigh(S)[0],0,None)**0.5)@np.linalg.eigh(S)[1].T)
w=np.linalg.eigvalsh(Sh@ChTC@Sh)[::-1]
tot=w.sum()
for k in [8,10,12,14,16,18,20]:
    print("optimal non-causal proj: k=%d  rel err of signals u: %.4e"%(k,np.sqrt(max(w[k:].sum(),0)/tot)))
print("sigma (sqrt eig):", np.round(np.sqrt(w[:20]),5))
# observability Gramian via squaring
Qg=C.T@C.copy(); A=M.T
for _ in range(14):
    Qg = Qg + A@Qg@A.T; A=A@A
    if np.abs(A).max()<1e-16: break
Qg=(Qg+Qg.T)/2
jit=1e-12*float(np.trace(S))/n
X=np.linalg.cholesky(S+jit*np.eye(n)); Y=np.linalg.cholesky(Qg+1e-14*float(np.trace(Qg))/n*np.eye(n))
U1,sv,Vt1=np.linalg.svd(X.T@Y)
print("empirical Hankel sv:", np.round(sv[:24],5))
k=14
Wb=X@U1[:,:k]@np.diag(sv[:k]**-0.5)
Wib=Wb.T@np.linalg.inv(Wb.T@Wb)
print("Wib check:", np.abs(Wib@Wb-np.eye(k)).max())
Mr=Wib@M@Wb; Br=Wib@Bm; dr=Wib@dc; Cr=C@Wb
print("spectral radius Mr:", np.abs(np.linalg.eigvals(Mr)).max())
qabs=np.abs(Wib@Z.T)
print("q range: max %.4f"%qabs.max())
inb=2*np.abs(Br).sum(1).max(); db=2*np.abs(dr).max()
fb=2*np.abs(Mr-0.5*np.eye(k)).sum(1).max()*qabs.max()
print("bounds: input %.3g const %.3g feedback %.3g"%(inb,db,fb))
Dsc=min(1e8/(np.abs(Cr).max()*1.1), max(inb,db,fb)/1e-4)
print("Dscale=%.3g -> C_p max=%.3g"%(Dsc,np.abs(Cr).max()*Dsc))
Cp=Cr*Dsc
Winp=2*Br/Dsc; binp=2*dr/Dsc; Gp=4*(Mr-0.5*np.eye(k))
Wih=np.zeros((132,8)); bih=np.zeros(132); Whh=np.zeros((132,44)); bhh=np.zeros(132); Vm=np.zeros((8,44)); cm=np.zeros(8)
Aw,Ab,Ah,Abh,AV=D["A_W_ih"],D["A_b_ih"],D["A_W_hh"],D["A_b_hh"],D["A_V"]
Bw,Bb,Bh,Bbh,BV=D["B_W_ih"],D["B_b_ih"],D["B_W_hh"],D["B_b_hh"],D["B_V"]
Wih[0:16]=Aw[:H][coreA]; Wih[16:30]=Bw[:H][coreB]
Wih[44:60]=Aw[H:2*H][coreA]; Wih[60:74]=Bw[H:2*H][coreB]
Wih[88:104]=Aw[2*H:][coreA]; Wih[104:118]=Bw[2*H:][coreB]; Wih[118:132]=Winp
bih[0:16]=Ab[:H][coreA]; bih[16:30]=Bb[:H][coreB]
bih[44:60]=Ab[H:2*H][coreA]; bih[60:74]=Bb[H:2*H][coreB]
bih[88:104]=Ab[2*H:][coreA]; bih[104:118]=Bb[2*H:][coreB]; bih[118:132]=binp
Whh[0:16,0:16]=Ah[:H][np.ix_(coreA,coreA)]; Whh[0:16,30:44]=Cp[0:16]
Whh[16:30,16:30]=Bh[:H][np.ix_(coreB,coreB)]; Whh[16:30,30:44]=Cp[52:66]
Whh[44:60,0:16]=Ah[H:2*H][np.ix_(coreA,coreA)]; Whh[44:60,30:44]=Cp[16:32]
Whh[60:74,16:30]=Bh[H:2*H][np.ix_(coreB,coreB)]; Whh[60:74,30:44]=Cp[66:80]
Whh[88:104,0:16]=Ah[2*H:][np.ix_(coreA,coreA)]; Whh[88:104,30:44]=Cp[32:48]
Whh[104:118,16:30]=Bh[2*H:][np.ix_(coreB,coreB)]; Whh[104:118,30:44]=Cp[80:94]
Whh[118:132,30:44]=Gp
bhh[0:16]=Abh[:H][coreA]; bhh[16:30]=Bbh[:H][coreB]
bhh[44:60]=Abh[H:2*H][coreA]; bhh[60:74]=Bbh[H:2*H][coreB]
bhh[88:104]=Abh[2*H:][coreA]; bhh[104:118]=Bbh[2*H:][coreB]; bhh[118:132]=0
Vm[0:4,0:16]=AV[:,coreA]; Vm[0:4,30:44]=Cp[48:52]
Vm[4:8,16:30]=BV[:,coreB]; Vm[4:8,30:44]=Cp[94:98]
cm[0:4]=D["A_c"]; cm[4:8]=D["B_c"]
print("finite:", np.all(np.isfinite(Wih)),np.all(np.isfinite(Whh)),np.all(np.isfinite(Vm)))
np.savez("/work/answer.npz", W_ih=Wih, W_hh=Whh, b_ih=bih, b_hh=bhh, V=Vm, c=cm)
np.savez("/work/reduction.npz", Mr=Mr,Br=Br,dr=dr,Cr=Cr,Wb=Wb,Wib=Wib,sv=sv,Dsc=Dsc,
         coreA=coreA,bbA=bbA,coreB=coreB,bbB=bbB)
print("saved. max|W_ih|=%.3g max|W_hh|=%.3g max|V|=%.3g"%(np.abs(Wih).max(),np.abs(Whh).max(),np.abs(Vm).max()))
