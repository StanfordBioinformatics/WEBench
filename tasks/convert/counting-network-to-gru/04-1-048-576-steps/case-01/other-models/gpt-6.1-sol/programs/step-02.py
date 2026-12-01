# WHY: Canonicalize the source weights and bound a proposed counter encoding analytically, without running either network.
import numpy as np
s=np.load("/work/source_weights.npz")
auto=[4,8,11,12,16,17,22,23,25,29,31,35,39,40,45,46]
sc=np.ones(48)
for i in auto:
    sc[i]=2*np.max(np.abs(s["U"][i,:2]))
sc[[9,18,37,34,44,6,3,7,10,38,27,0]]=[4,.5,.125,8,2,8,8,16,.5,.0625,4,16]
sc[[21,20,32,1,30,47]]=[4,2,1,1/16,16,2]
sc[[2,13,5,28,36,42,14,26,15,33,19,24,43,41]]=[8,8,8,1,.5,8,1,16,.125,.125,.25,4,.5,.25]
labels={i:f"a{i}" for i in auto}
labels.update({9:"xp0",18:"xm0",37:"xp1",34:"xm1",44:"xp2",6:"xm2",
               3:"xp3",7:"xm3",10:"xp4",38:"xm4",27:"xp5",0:"xm5",
               21:"constant",20:"first_pulse",32:"count55",1:"pulse55",
               30:"count176",47:"pulse176",2:"read_minus",13:"read_plus",
               5:"first_plus_gate",28:"first_minus_gate",36:"first_plus_hold",42:"first_minus_hold",
               14:"hold55_plus_gate",26:"hold55_minus_gate",15:"hold55_plus",33:"hold55_minus",
               19:"hold176_plus_gate",24:"hold176_minus_gate",43:"hold176_plus",41:"hold176_minus"})
wc=s["W"]*sc[None,:]/sc[:,None]
uc=s["U"]/sc[:,None]
bc=s["b"]/sc
vc=s["V"]*sc[None,:]
for i in range(48):
    terms=[(labels[j],float(wc[i,j])) for j in np.flatnonzero(wc[i])]
    print(labels[i], "rec", terms, "input",uc[i].tolist(),"bias",bc[i])
for j in range(4):
    print("OUTPUT",j,"constant",s["c"][j],
          [(labels[i],float(vc[j,i])) for i in np.flatnonzero(vc[j])])
np.savez("/work/canonical.npz", W=wc,U=uc,b=bc,V=vc,c=s["c"],scales=sc,auto=auto)
# For F_j = tanh(F_{j-1}+eps), use L_j <= F_j <= L_j+err_j.
# This is an analytic Taylor bound, not an evaluation of that recurrence.
eps=1e-4
def level_bounds(j):
    s3=(j*(j+1)/2)**2
    L=j*eps-eps**3*s3/3
    err=eps**5*sum(k*k*((k-1)*k/2)**2/3 + 2*k**5/15 for k in range(1,j+1))
    return L,L+err
thresholds=[]
for N in [55,176]:
    false_upper=level_bounds(N-3)[1]+2*eps
    true_lower=level_bounds(N-1)[0]+eps
    theta=(false_upper+true_lower)/2
    margin=(true_lower-false_upper)/2
    thresholds.append(theta)
    print("COUNTER",N,"threshold",theta,"certified margin",margin,
          "gate margin at gain 1e6",1e6*margin,
          "max level bound",level_bounds(N-1))
np.save("/work/counter_thresholds.npy",thresholds)
