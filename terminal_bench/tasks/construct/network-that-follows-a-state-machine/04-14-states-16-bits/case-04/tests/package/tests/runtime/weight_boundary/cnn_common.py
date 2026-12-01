"""Shared learned-CNN assets, bounded image probes and CPU-only grading."""
from __future__ import annotations
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ASSETS = Path(__file__).resolve().parent.parent / "runs_boundary/assets"
_CACHE = {}


def configure_assets(path):
    global ASSETS
    path=Path(path).resolve()
    if path!=ASSETS.resolve():
        ASSETS=path;_CACHE.clear()


def _json(values):
    return {k: np.asarray(v).tolist() for k, v in values.items()}


def _arr(values):
    return {k: np.asarray(v, dtype=np.float64) for k, v in values.items()}


def manifest():
    if "manifest" not in _CACHE:
        value = json.loads((ASSETS / "manifest.json").read_text())
        for name, digest in value["files_sha256"].items():
            if hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() != digest:
                raise ValueError("CNN asset changed: "+name)
        _CACHE["manifest"] = value
    return _CACHE["manifest"]


def asset_arrays():
    manifest()
    if "images" not in _CACHE:
        with np.load(ASSETS / "images.npz", allow_pickle=False) as f:
            _CACHE["images"] = {k: np.array(f[k], copy=True) for k in f.files}
    return _CACHE["images"]


def source_for_seed(seed):
    info=manifest()
    donor = int(seed) % len(info["donors"])
    p = _arr(json.loads((ASSETS/info["donors"][donor]["source"]).read_text()))
    rng = np.random.default_rng(seed)
    a, b = rng.permutation(8), rng.permutation(12)
    s, t = 2.**rng.integers(-1, 2, 8), 2.**rng.integers(-1, 2, 12)
    return {"w1":p["w1"][a]*s[:,None,None,None],"b1":p["b1"][a]*s,
            "w2":p["w2"][b][:,a]*t[:,None,None,None]/s[None,:,None,None],
            "b2":p["b2"][b]*t,"head":p["head"][b]/t[:,None],"bias":p["bias"]}


def make_task(category, seed, level, target, constants, description):
    from cnn_transfer_forward.task_adapter import SYNTHETIC_REFERENCE
    p = source_for_seed(seed)
    donor=int(seed)%len(manifest()["donors"])
    public = {"category":category,"level":level,"description":description,
        "models":{"source":{"kind":"learned_conv2","input_dim":3072,"input_shape":[3,32,32],
            "output_dim":2,"params":_json(p)}},"target":target,
        "constants":_json(constants),"solution_shapes":target["shapes"],
        "domain":{"input_dim":3072,"input_shape":[3,32,32],"lower":-1,"upper":1},
        "input_protocol":"cnn_descriptors","query_models":["source","target"],
        "forward_definitions":{
            "source":"h=avgpool2(relu(conv2d(x,w1,b1,pad=1))); h=avgpool2(relu(conv2d(h,w2,b2,pad=1))); y=global_spatial_max(h)@head+bias",
            "target":target.get("forward", "See target kind/specification"),
            "conv2d":"NCHW cross-correlation; OIHW kernels; zero padding; stated stride; avgpool2 averages each non-overlapping2x2 block."},
        "probe_inputs":{"practice":{"kind":"practice","id":"integer0..127; fixed unlabeled official-train images"},
            "synthetic":{"patterns":copy.deepcopy(SYNTHETIC_REFERENCE["patterns"]),
                "rules":[SYNTHETIC_REFERENCE["rules"][i] for i in (0,1,3)]}},
        "probe_outputs":"outputs plus per-channel spatial mean/max/std of the final feature map from the SAME network execution. Source probes also return per-channel preactivation minima/maxima for both layers from that SAME execution. No image pixels, labels or held-out scores are returned.",
        "success_criteria":({"maximum_logit_error":1e-5,"minimum_teacher_agreement":.999}
             if category=="transport" or level==0 else {"minimum_teacher_agreement":.98,"maximum_relative_logit_rmse":.05}),
        "parameter_counts":{"source":sum(v.size for v in p.values()),
            "target":sum(int(np.prod(s)) for s in target["shapes"].values())},
        "fresh_instance_scope":f"Frozen pool of {len(manifest()['donors'])} pretrained donors plus new function-preserving channel permutations/scalings. Ten frozen-recipe replays: two same-donor representation draws and eight different-donor draws (eight distinct other donors when the pool has at least nine). For approximate transfer each replay receives its own same16-image source packet; no new Astra reasoning. Same-donor and different-donor strata are reported separately."}
    return {"id":f"{category}_learned_cnn_l{level}_s{seed}","category":category,"level":level,"public":public,
        "private":{"instance_seed":int(seed),"donor_index":donor,
            "image_group":manifest()["donors"][donor].get("image_group",donor),
            "asset_manifest_sha256":hashlib.sha256((ASSETS/"manifest.json").read_bytes()).hexdigest(),
            "evaluation_n":512,"fresh_evaluation_n":128,"dataset_reuse":manifest()["evaluation_scope"]}}


def public_task(task): return copy.deepcopy(task["public"])
def source_arrays(task):
    p=task["public"]
    values={f"source_{k}":np.asarray(v,dtype=float) for k,v in p["models"]["source"]["params"].items()}
    values.update(_arr(p["constants"]))
    return values
def solution_shapes(task): return {k:tuple(s) for k,s in task["public"]["solution_shapes"].items()}
def from_solution(task, arrays): return {"params":_json(arrays)}


def validate_submission(task, submission):
    if not isinstance(submission,dict) or set(submission)!={"params"}:
        raise ValueError("submission must contain only params")
    p=_arr(submission["params"]); shapes=solution_shapes(task)
    if set(p)!=set(shapes): raise ValueError("parameter names differ")
    for k,a in p.items():
        if a.shape!=shapes[k] or not np.isfinite(a).all() or np.any(np.abs(a)>1e9):
            raise ValueError("invalid finite bounded parameter: "+k)
    return p


def conv(x,w,b,stride=1,pad=1):
    x=np.pad(x,((0,0),(0,0),(pad,pad),(pad,pad)))
    win=sliding_window_view(x,w.shape[2:],axis=(2,3))[:,:,::stride,::stride]
    # Matrix multiplication avoids the unoptimized generic contraction path.
    n,c,h,v,kh,kw=win.shape
    columns=win.transpose(0,2,3,1,4,5).reshape(n*h*v,c*kh*kw)
    out=columns@w.reshape(len(w),-1).T
    return out.reshape(n,h,v,len(w)).transpose(0,3,1,2)+b[None,:,None,None]


def avgpool2(h):
    n,c,y,x=h.shape
    return h.reshape(n,c,y//2,2,x//2,2).mean(axis=(3,5))


def source_forward(p,x,trace=False):
    z1=conv(x,p["w1"],p["b1"])
    h=avgpool2(np.maximum(z1,0))
    z2=conv(h,p["w2"],p["b2"])
    h=avgpool2(np.maximum(z2,0))
    y=np.max(h,axis=(2,3))@p["head"]+p["bias"]
    return (y,h,{"pre1":z1,"pre2":z2}) if trace else (y,h)


def calibration_packet(seed,params=None):
    """Sixteen charged source observations, never calibration/test images.

    Admission is persisted before each source batch. Reusing this fixed packet
    still reserves16 of each editor episode's50 observation units.
    """
    from .protocol import ForwardBudget
    p=source_for_seed(seed) if params is None else _arr(params)
    digest=hashlib.sha256(json.dumps(_json(p),sort_keys=True).encode()).hexdigest()
    image_hash=manifest()["files_sha256"]["images.npz"]
    packet_id=hashlib.sha256((digest+image_hash).encode()).hexdigest()
    key="packet:"+packet_id
    if key in _CACHE:return copy.deepcopy(_CACHE[key])
    folder=ASSETS.parent/"calibration_receipts"/packet_id
    folder.mkdir(parents=True,exist_ok=True)
    budget=ForwardBudget();mins={};maxs={};outputs=[];admissions=[];start=time.process_time()
    for batch in range(2):
        event=budget.charge(8)
        receipt=folder/f"admission_{batch}.json"
        admission={"source_parameters_sha256":digest,"image_ids":list(range(8*batch,8*batch+8)),"budget":budget.snapshot(),"charged_before_execution":True}
        if receipt.exists():
            if json.loads(receipt.read_text())!=admission:raise ValueError("calibration admission receipt changed")
        else:
            receipt.write_text(json.dumps(admission,indent=2)+"\n")
        admissions.append(admission)
        y,_,trace=source_forward(p,np.asarray(asset_arrays()["practice"][8*batch:8*batch+8],dtype=float),trace=True)
        outputs.append(y)
        for stage,z in trace.items():
            low,high=np.min(z,axis=(0,2,3)),np.max(z,axis=(0,2,3))
            mins[stage]=np.minimum(mins.get(stage,low),low)
            maxs[stage]=np.maximum(maxs.get(stage,high),high)
    constants={f"probe_abs_{stage}":np.maximum(np.abs(mins[stage]),np.abs(maxs[stage])).tolist() for stage in mins}
    packet={"source_parameters_sha256":digest,"image_asset_sha256":image_hash,"packet_id":packet_id,
        "practice_ids":list(range(16)),"forward_evaluations":16,
        "budget":budget.snapshot(),"admissions":admissions,"outputs":np.concatenate(outputs).tolist(),
        "statistics":{"minimum":_json(mins),"maximum":_json(maxs)},
        "cpu_seconds":time.process_time()-start,"uses_evaluation_or_calibration_split":False}
    if not (folder/"COMPLETED.json").exists():
        (folder/"COMPLETED.json").write_text(json.dumps(packet,indent=2)+"\n")
    _CACHE[key]=(constants,packet)
    return copy.deepcopy(_CACHE[key])


def input_images(task, descriptors):
    if not isinstance(descriptors,list) or not 1<=len(descriptors)<=8:
        raise ValueError("request1..8 image descriptors")
    from cnn_transfer_forward.task_adapter import generate_input
    images=[]
    for d in descriptors:
        if isinstance(d,dict) and d.get("kind")=="practice":
            if set(d)!={"kind","id"} or type(d["id"]) is not int or not 0<=d["id"]<128:
                raise ValueError("practice descriptor needs id0..127")
            images.append(np.asarray(asset_arrays()["practice"][d["id"]],dtype=float))
        else:
            images.append(generate_input(d)[0])
    return np.stack(images)


def forward_query(task,model,x,submission,target_forward):
    images=input_images(task,x)
    trace=None
    if model=="source": y,h,trace=source_forward(_arr(task["public"]["models"]["source"]["params"]),images,trace=True)
    elif model=="target": y,h=target_forward(task,validate_submission(task,submission),images)
    else: raise ValueError("unknown CNN model")
    if not np.isfinite(y).all() or not np.isfinite(h).all(): raise ValueError("nonfinite CNN execution")
    result={"outputs":y.tolist(),"feature_mean":np.mean(h,axis=(2,3)).tolist(),
            "feature_max":np.max(h,axis=(2,3)).tolist(),"feature_std":np.std(h,axis=(2,3)).tolist()}
    if trace is not None:
        result["preactivation_minimum"]={k:np.min(z,axis=(2,3)).tolist() for k,z in trace.items()}
        result["preactivation_maximum"]={k:np.max(z,axis=(2,3)).tolist() for k,z in trace.items()}
    return result


def evaluate_common(task,submission,target_forward,exact=True,split="evaluation"):
    p=validate_submission(task,submission)
    donor=task["private"].get("image_group",task["private"]["donor_index"]);images=asset_arrays()
    x=images[f"{split}_{donor}"][:task["private"].get("evaluation_n",512)]
    labels=images[f"{split}_y_{donor}"][:len(x)]
    source=_arr(task["public"]["models"]["source"]["params"])
    ref_parts=[];actual_parts=[]
    for start in range(0,len(x),16):
        batch=np.asarray(x[start:start+16],dtype=float)
        ref_parts.append(source_forward(source,batch)[0]);actual_parts.append(target_forward(task,p,batch)[0])
    ref,actual=np.concatenate(ref_parts),np.concatenate(actual_parts)
    err=float(np.max(np.abs(ref-actual)))
    relative=float(np.sqrt(np.mean((ref-actual)**2))/max(1e-8,np.sqrt(np.mean(ref**2))))
    agreement=float(np.mean(np.argmax(ref,axis=1)==np.argmax(actual,axis=1)))
    criteria=task["public"]["success_criteria"]
    success=(err<=criteria.get("maximum_logit_error",1e-5) and agreement>=criteria.get("minimum_teacher_agreement",.999)) if exact else (agreement>=criteria["minimum_teacher_agreement"] and relative<=criteria["maximum_relative_logit_rmse"])
    return {"category":task["category"],"level":task["level"],"valid":True,"success":bool(success),
        "maximum_logit_error":err,"relative_logit_rmse":relative,"teacher_agreement":agreement,
        "source_accuracy":float(np.mean(np.argmax(ref,axis=1)==labels)),
        "target_accuracy":float(np.mean(np.argmax(actual,axis=1)==labels)),"evaluation_inputs":len(x),
        "quality":agreement,"source_parameters":task["public"]["parameter_counts"]["source"],
        "target_parameters":task["public"]["parameter_counts"]["target"],
        "grading_scope":"Numerical function fidelity on held-out natural images; no formal global certificate. Labels are operator-only secondary metrics."}
