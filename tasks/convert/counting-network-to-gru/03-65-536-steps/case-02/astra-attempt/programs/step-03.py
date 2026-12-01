# WHY: Verify an algebraic decomposition by reconstructing source weights, not by running inputs.
import numpy as np
src=np.load("/work/source_weights.npz")
scale=np.array([2,4,.125,.5,2,.0625,1,.25,16,1,8,8,2,.5,.5,.25,
                4,.125,16,.25,.0625,2,4,.125,.125,8,16,16,4,.0625,
                .25,2,2,.0625,.0625,.5,.0625,2,8,16,.0625,.25,8,4,2,
                .125,.25,4,.0625,2,16,16],dtype=np.float64)
A=src["W"]*scale[None,:]/scale[:,None]
B=src["U"]/scale[:,None]
d=src["b"]/scale
O=src["V"]*scale[None,:]
groups={"A":[5,23,40,42,45,49],"B":[31,44],"C":[26,41],"D":[4,6,16,22,28,37]}
trans={
    "A":{(-1,-1):31,(-1,1):16,(1,-1):4,(1,1):49},
    "B":{(-1,-1):5,(-1,1):42,(1,-1):23,(1,1):28},
    "C":{(-1,-1):37,(-1,1):44,(1,-1):6,(1,1):26},
    "D":{(-1,-1):41,(-1,1):40,(1,-1):22,(1,1):45},
}
AA=np.zeros_like(A); BB=np.zeros_like(B); dd=np.zeros_like(d)
def row(i, pairs=(), bias=0, inp=None):
    for j,v in pairs: AA[i,j]+=v
    dd[i]=bias
    if inp is not None: BB[i]=inp
for g,ts in trans.items():
    for signs,i in ts.items():
        row(i, [(j,1) for j in groups[g]], bias=-1 if g!="A" else 0,
            inp=[signs[0]/2,signs[1]/2,0])
        if g=="A": AA[i,2]=-1
row(2,bias=1)
row(36,[(2,-1)],bias=1)
event=groups["A"]+groups["D"]
row(33,[(33,1),(12,-139)]+[(j,1) for j in event])
row(12,[(33,1),(12,-139)]+[(j,1) for j in event],bias=-138)
row(27,[(27,1),(12,1),(21,-69)])
row(21,[(27,1),(12,1),(21,-69)],bias=-68)
pos=[11,7,48,30,47,19,50,18]
neg=[20,14,0,24,46,10,34,25]
row(pos[0],inp=[0,0,1]); row(neg[0],inp=[0,0,-1])
for chain in [pos,neg]:
    for now,prev in zip(chain[1:],chain[:-1]): row(now,[(prev,1)])
for gatep,gaten,holdp,holdn,pulse,delay in [
    (32,13,1,35,36,0),(15,43,38,51,12,6),(8,9,29,17,21,1)]:
    row(gatep,[(pos[delay],1),(pulse,1)],bias=-1)
    row(gaten,[(neg[delay],1),(pulse,1)],bias=-1)
    row(holdp,[(holdp,1),(gatep,1),(pulse,-1)])
    row(holdn,[(holdn,1),(gaten,1),(pulse,-1)])
nonB=groups["A"]+groups["C"]+groups["D"]
row(39,[(pos[7],1)]+[(j,1) for j in nonB],bias=-1)
row(3,[(neg[7],1)]+[(j,1) for j in nonB],bias=-1)
OO=np.zeros_like(O)
for g,v in [("A",2),("C",-2),("D",1)]: OO[0,groups[g]]=v
OO[0,12]=-1
OO[1,18]=-1.5; OO[1,25]=1.5; OO[1,12]=1
OO[3,39]=1.5; OO[3,3]=-1.5; OO[3,21]=1
for ids,coeff in [
    ([32,1,13,35], np.array([0,0,2,0])),
    ([15,38,43,51], np.array([0,-2,-1,2])),
    ([8,29,9,17], np.array([0,2,0,1]))]:
    for i,sign in zip(ids,[1,1,-1,-1]): OO[:,i]=sign*coeff
for name,a,b in [("W",A,AA),("U",B,BB),("b",d,dd),("V",O,OO)]:
    err=np.max(np.abs(a-b))
    print(name,"decomposition max discrepancy",err)
    assert err==0
print("Verified constants:",src["c"])
np.savez("/work/decomposition.npz",scale=scale,A=A,B=B,d=d,O=O)
