# WHY: Construct the merged GRU by a weight-only shared-subspace transformation; generate inputs solely for EXECUTE validation.
import numpy as np, json
d=np.load("/work/shared_subspace.npz")
Q=d["Q"][:,:16]; M=Q.T@d["L"]@Q
U=Q.T@d["U"]; b=Q.T@d["b"]
alpha=1e-3
H=48
net={"W_ih":np.zeros((3*H,8)), "W_hh":np.zeros((3*H,H)),
     "b_ih":np.zeros(3*H), "b_hh":np.zeros(3*H),
     "V":np.zeros((8,H)), "c":np.zeros(8)}
lo=30; bank=np.arange(lo,lo+16)
offset=0; lin_offset=0
for j,p in enumerate(("A","B")):
    q=np.load("/work/source_"+p+".npz")
    s=np.load("/work/structure_"+p+".npz")
    core=s["core"]; lin=s["lin"]; nc=len(core)
    dest=np.arange(offset,offset+nc)
    embed=Q[lin_offset:lin_offset+len(lin)]/alpha
    for g in range(3):
        src=64*g+core; dst=H*g+dest
        net["W_ih"][dst]=q["W_ih"][src]
        net["b_ih"][dst]=q["b_ih"][src]
        net["b_hh"][dst]=q["b_hh"][src]
        net["W_hh"][np.ix_(dst,dest)]=q["W_hh"][np.ix_(src,core)]
        net["W_hh"][np.ix_(dst,bank)]=q["W_hh"][np.ix_(src,lin)]@embed
    out=np.arange(4*j,4*j+4)
    net["V"][np.ix_(out,dest)]=q["V"][:,core]
    net["V"][np.ix_(out,bank)]=q["V"][:,lin]@embed
    net["c"][out]=q["c"]
    offset+=nc; lin_offset+=len(lin)
net["b_ih"][bank]=100.0
net["b_ih"][H+bank]=-100.0
net["W_ih"][2*H+bank]=alpha*U
net["W_hh"][np.ix_(2*H+bank,bank)]=M
net["b_ih"][2*H+bank]=alpha*b
np.savez("/work/answer.npz",**net)
np.savez("/work/shared16.npz",**net)
print("Saved 48-unit GRU; largest entry",max(np.max(np.abs(a)) for a in net.values()))
print("Linear reconstruction residual",np.linalg.norm(d["U"]-Q@U))
rng=np.random.default_rng(20260911)
X=np.zeros((40,256,8))
for i in range(len(X)):
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(256,t+length),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        a=int(rng.integers(16,65))
        X[i,:,c]=rng.integers(-a,a+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=int(rng.integers(32,65))*rng.choice([-1,1])/64
            rel=rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(256,t+length),6]=a
            X[i,t:min(256,t+length),7]=rel*a
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for i in range(8):
    np.save(f"/work/inputs_{i}.npy",X[5*i:5*i+5])
with open("/work/design.json","w") as f:
    json.dump({"core_A":16,"core_B":14,"shared_linear":16,"zero_units":2,"linear_scale":alpha,
               "method":"joint weight-derived reachable subspace; no behavioral fitting"},f,indent=2)
