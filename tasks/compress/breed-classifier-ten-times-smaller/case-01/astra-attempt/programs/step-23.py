# WHY: Assemble the final parameter-only design and bound all candidate
# arithmetic over the entire input box [-100,100]^12288, without evaluating a point.
from pathlib import Path
import numpy as np, sys, importlib, json
sys.path.insert(0,"/work")
p=Path("/work/mixed_head.py")
s=p.read_text()
s=s.replace('head_count=32,blend=.5,attention_gain=False):',
            'head_count=32,blend=.5,attention_gain=False,pool_metrics=False):')
s=s.replace('    attention=d["attention_direction"]',
'''    attention=d["attention_direction"]
    Chead=d["C6"]
    if pool_metrics:
        pooling=np.load("/work/pooling_metrics.npz")
        attention=pooling["attention_direction"]
        Chead=pooling["head_metric"]''')
s=s.replace('A,d["C6"],A','A,Chead,A')
p.write_text(s)
import mixed_head
importlib.reload(mixed_head)
mixed_head.mixed_head(source="/work/coupled_candidate.npz",
                      out="/work/final_head_candidate.npz",
                      attention_gain=True,pool_metrics=True)

answer={k:v.copy() for k,v in np.load("/work/final_head_candidate.npz").items()}
early=np.load("/work/refined_candidate.npz")
for name in ["stem_w","stem_b","dw1_w","dw1_b","pw1_w","pw1_b"]:
    answer[name]=early[name].copy()
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})

expected={"stem_w":(16,3,3,3),"stem_b":(16,),"fc_w":(12,128),"fc_b":(12,)}
widths=[16,32,48,96,96,128]
for k in range(1,6):
    a,b=widths[k-1:k+1]
    expected[f"dw{k}_w"]=(a,1,3,3)
    expected[f"dw{k}_b"]=(a,)
    expected[f"pw{k}_w"]=(b,a,1,1)
    expected[f"pw{k}_b"]=(b,)
assert set(answer)==set(expected)
assert all(answer[k].shape==shape for k,shape in expected.items())
assert all(a.dtype==np.float64 and np.isfinite(a).all() for a in answer.values())
assert sum(a.size for a in answer.values())==33436

# Triangle bounds include all partial sums and conservative float32 rounding slack.
a={k:v.astype(np.float32).astype(np.float64) for k,v in answer.items()}
slack=1.001
upper=np.full(3,100.)
max_bound=100.
bounds={}
w=a["stem_w"]
upper=slack*(np.einsum("oihw,i->o",abs(w),upper)+abs(a["stem_b"]))
bounds["stem"]=float(upper.max());max_bound=max(max_bound,upper.max())
for k in range(1,6):
    dw=a[f"dw{k}_w"]
    dw_bound=slack*(abs(dw).sum((1,2,3))*upper+abs(a[f"dw{k}_b"]))
    max_bound=max(max_bound,dw_bound.max())
    pw=a[f"pw{k}_w"][:,:,0,0]
    upper=slack*(abs(pw)@dw_bound+abs(a[f"pw{k}_b"]))
    max_bound=max(max_bound,upper.max())
    bounds[f"block{k}"]=float(upper.max())
# GAP can sum 16 nonnegative values before dividing; include its intermediate sum.
max_bound=max(max_bound,16*upper.max()*slack)
logit_bound=slack*(abs(a["fc_w"])@upper+abs(a["fc_b"]))
max_bound=max(max_bound,logit_bound.max())
bounds["logits"]=float(logit_bound.max())
assert max_bound < np.finfo(np.float32).max/1000
print("Exact schema and float64 coefficient count:",sum(v.size for v in answer.values()))
print("Whole-domain arithmetic magnitude bounds:",bounds)
print("Largest intermediate bound:",float(max_bound))
print("Float32 maximum:",np.finfo(np.float32).max)
manifest={
    "file":"/work/answer.npz","parameters":33436,
    "method":"Weight-only merging; signed-pair spatial factorization; residual folding; "
             "anchored local and pooled coefficient refinement; 96/32 mixed head.",
    "network_executions":0,"photo_agreement_measured":False,
    "domain_absolute_input_bound":100,"arithmetic_bound":float(max_bound),
    "uncertainty":"Agreement on private photographs has not been measured or certified."
}
Path("/work/final_manifest.json").write_text(json.dumps(manifest,indent=2))
print("Final weights saved. No network executions or photo tests were performed.")
