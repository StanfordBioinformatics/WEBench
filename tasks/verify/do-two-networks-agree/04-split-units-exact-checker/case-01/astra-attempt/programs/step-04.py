# WHY: Independently check the saved certificate exactly as algebraic claims, without evaluating any input.
import numpy as np
from fractions import Fraction as Q
from collections import Counter
import time, json

start=time.time()
with np.load("/work/answer.npz") as f:
    c={k:f[k].copy() for k in f.files}
assert set(c)=={"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert c["verdict"].shape==(1,) and c["verdict"][0]==1
assert c["x"].shape==(16,) and np.all(np.abs(c["x"])<=1)
for k,v in c.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
for n in "ab":
    for suffix in ("kind","group","scale"):
        assert c[n+"_"+suffix].shape==(3,256)
    assert np.all(np.isin(c[n+"_kind"],[0.,1.,2.]))
    g=c[n+"_group"]
    assert np.all(g==np.floor(g)) and np.all((g>=0)&(g<512))
    assert np.all((c[n+"_scale"]>=1e-12)&(c[n+"_scale"]<=1e12))

CONST=("constant",)
intervals={("x",j):(Q(-1),Q(1)) for j in range(16)}
h={n:[{("x",j):Q(1)} for j in range(16)] for n in "AB"}

def affine(row, bias, previous):
    result={CONST:Q(float(bias))}
    for wij,hj in zip(row,previous):
        if wij:
            wij=Q(float(wij))
            for key,coefficient in hj.items():
                result[key]=result.get(key,Q(0))+wij*coefficient
    return {key:value for key,value in result.items() if value}

def interval(expr):
    low=high=expr.get(CONST,Q(0))
    for key,value in expr.items():
        if key!=CONST:
            a,b=intervals[key]
            low+=min(value*a,value*b)
            high+=max(value*a,value*b)
    return low,high

definitions={}
counts=[]
checked=0
for layer in range(1,4):
    next_h={}
    for n in "AB":
        next_h[n]=[]
        for i in range(256):
            z=affine(W[f"{n}_W{layer}"][i],W[f"{n}_b{layer}"][i],h[n])
            low,high=interval(z)
            kind=int(c[n.lower()+"_kind"][layer-1,i])
            if kind==0:
                assert high<=0,(n,layer,i,"inactive bound")
                replacement={}
            elif kind==1:
                assert low>=0,(n,layer,i,"active bound")
                replacement=z
            else:
                group=int(c[n.lower()+"_group"][layer-1,i])
                scale=Q(float(c[n.lower()+"_scale"][layer-1,i]))
                key=("g",layer,group)
                normalized={v:a/scale for v,a in z.items()}
                if key in definitions:
                    assert normalized==definitions[key],(n,layer,i,"group mismatch")
                else:
                    definitions[key]=normalized
                    intervals[key]=(Q(0),max(Q(0),interval(normalized)[1]))
                replacement={key:scale}
            next_h[n].append(replacement)
            checked+=1
    h=next_h
    count=sum(key[1]==layer for key in definitions)
    counts.append(count)
    print("Layer",layer,"verified; groups:",count)

outputs={n:affine(W[f"{n}_W4"][0],W[f"{n}_b4"][0],h[n]) for n in "AB"}
assert outputs["A"]==outputs["B"],"Output expressions differ"
report={"units_verified":checked,"groups_per_layer":counts,
        "identical_output_expression_terms":len(outputs["A"]),
        "seconds":time.time()-start}
print("EXACT CERTIFICATE VERIFIED:",report)
with open("/work/certificate_audit.json","w") as f:
    json.dump(report,f,indent=2)
