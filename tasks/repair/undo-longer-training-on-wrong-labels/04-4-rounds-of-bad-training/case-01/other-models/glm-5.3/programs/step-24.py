# WHY: In the surrogate, compute (1) the bias-only repair ceiling (per-class mean logit correction),
# (2) per-pair margin damage decomposition for suppressed-vs-anchor, (3) the weight-only observable
# tau-differences (C2_anchor - C2_sup)·u and their relation to the needed bias shifts, to design a
# weight-only formula.
import numpy as np, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys; sys.path.insert(0,'/work')
from sur import CATG,BUL,HND,SUPC,SUPD
def gstat(pn,ph,Y):
    d=(pn==Y).astype(float)-(ph==Y).astype(float)
    m=d.mean()*100; s=d.std(ddof=1); return m, m-1.96*s/np.sqrt(len(d))
def report(tag,pn,ph,Yt):
    g1=gstat(pn,ph,Yt); hnd=np.isin(Yt,HND); g2=gstat(pn[hnd],ph[hnd],Yt[hnd])
    pb=[int(round((pn[Yt==b]==b).mean()*100)) for b in range(12)]
    print('%-30s g1 %7.2f (%7.2f) g2 %6.2f (%6.2f) pb %s'%(tag,g1[0],g1[1],g2[0],g2[1],pb))
for sfn in ['/work/surG2_0.npz','/work/surG2_1.npz']:
    z=np.load(sfn)
    Ah,ah,Ch,ch=z['Ah'],z['ah'],z['Ch'],z['ch']
    A2,a2,C2,c2=z['A2'],z['a2'],z['C2'],z['c2']
    Gt,Yt=z['Gt'],z['Yt']
    Hh=np.maximum(Gt@Ah.T+ah,0); Lh=Hh@Ch.T+ch
    Hp=np.maximum(Gt@A2.T+a2,0); L2=Hp@C2.T+c2
    ph=Lh.argmax(1)
    print('\n==== %s healthy=%.3f'%(sfn,(ph==Yt).mean()))
    report('damaged',L2.argmax(1),ph,Yt)
    # bias-only ceiling
    e=(Lh-L2).mean(0)
    Lr=L2+e[None,:]
    report('bias-only ceiling',Lr.argmax(1),ph,Yt)
    print('   e:',e.round(2))
    # per-group mean corrections
    for nm,ix in [('cat',np.isin(Yt,CATG)),('dog',np.isin(Yt,BUL)),('hnd',np.isin(Yt,HND))]:
        print('   mean corr for %s photos: %s'%(nm,(Lh-L2)[ix].mean(0).round(2)))
    # weight-only observables
    ucat=C2[0]-C2[SUPC].mean(0); nuc=np.linalg.norm(ucat); ucat/=nuc
    udog=C2[11]-C2[SUPD].mean(0); nud=np.linalg.norm(udog); udog/=nud
    tau_c=C2@ucat; tau_d=C2@udog
    print('   tau_c:',tau_c.round(2))
    print('   tau_d:',tau_d.round(2))
    print('   (C2_0 - C2_sup)·ucat per sup:',(tau_c[0]-tau_c[SUPC]).round(2))
    print('   (C2_11 - C2_sup)·udog per sup:',(tau_d[11]-tau_d[SUPD]).round(2))
    # margin damage for suppressed-vs-anchor, per group
    for grp,anc,sup,u in [(CATG,0,SUPC,ucat),(BUL,11,SUPD,udog)]:
        for j in sup:
            ix=(Yt==j)
            dmar=(L2[:,j]-L2[:,anc])[ix]-(Lh[:,j]-Lh[:,anc])[ix]
            print('   margin dmg %d vs %d: mean %6.2f std %.2f  | h.u mean %.2f  tau spread %.2f'%(j,anc,dmar.mean(),dmar.std(),(Hp[ix]@u).mean(),(C2[anc]-C2[j])@u))
    # candidate weight-only formula: e_j from tau spreads
    # try: e_anc = -k*(tau spread mean)/2 ; e_sup = +k*(...)...
    # quick test: use the structure e_j = alpha_j with alpha from tau:
    for k in [0.5,1.0,1.5,2.0]:
        ef=np.zeros(12)
        for grp,anc,sup,u in [(CATG,0,SUPC,ucat),(BUL,11,SUPD,udog)]:
            sp=(C2[anc]-C2[sup].mean(0))@u
            ef[anc]-=k*sp/2
            for j in sup: ef[j]+=k*sp/2
        Lr=L2+ef[None,:]
        report('bias-formula k=%.1f'%k,Lr.argmax(1),ph,Yt)
