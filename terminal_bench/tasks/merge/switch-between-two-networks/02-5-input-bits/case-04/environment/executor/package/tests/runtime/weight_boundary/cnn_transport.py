"""Exact learned-CNN transport under widening, polyphase and patch-basis changes.

Gold parameters depend only on released donor weights and public coordinates.
The public target architecture changes image sampling but preserves all phases;
the reference never estimates kernels from examples or uses hidden data.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CATEGORIES = ("transport",)

WIDEN_FORWARD = "h=avgpool2(relu(conv2d(x,w1,b1,pad=1))); h=avgpool2(relu(conv2d(h,w2,b2,pad=1))); y=amax(h,axis=(2,3))@head+bias. Hidden widths are16then48; input isNCHW3x32x32."
POLYPHASE_FORWARD = "u=space_to_depth2(x); h=relu(conv2d(u,w1,b1,pad=1)); h=reshape(h,(N,4,8,16,16)).mean(axis=1); u=space_to_depth2(h); h=relu(conv2d(u,w2,b2,pad=1)); h=reshape(h,(N,4,12,8,8)).mean(axis=1); y=amax(h,axis=(2,3))@head+bias. Convolution means cross-correlation."
BASIS_FORWARD = "u=space_to_depth2(x); u=transpose(transpose(u,(0,2,3,1))@patch_basis,(0,3,1,2)); h=relu(conv2d(u,w1,b1,pad=1)); h=reshape(h,(N,4,8,16,16)).mean(axis=1); u=space_to_depth2(h); h=relu(conv2d(u,w2,b2,pad=1)); h=reshape(h,(N,4,12,8,8)).mean(axis=1); y=amax(h,axis=(2,3))@head+bias. The fixed input basis is linear, without an offset; padding is zero after the basis change."
S2D_DEFINITION = "space_to_depth2(x): reshape N,C,H,W toN,C,H//2,2,W//2,2; transpose axes(0,3,5,1,2,4); reshape toN,4*C,H//2,W//2. Channel order isphase_y,phase_x,original_channel, with phase_y/phase_x each0then1."


def _conv2d(x, w, b):
    x, w, b = (np.asarray(v, dtype=np.float64) for v in (x, w, b))
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    patches = sliding_window_view(padded, (3, 3), axis=(2, 3))
    return np.einsum("nchwij,ocij->nohw", patches, w, optimize=True)+b[None, :, None, None]


def _avgpool2(h):
    n, c, height, width = h.shape
    return h.reshape(n, c, height//2, 2, width//2, 2).mean(axis=(3, 5))


def _space_to_depth2(x):
    n, c, height, width = x.shape
    return x.reshape(n, c, height//2, 2, width//2, 2).transpose(0, 3, 5, 1, 2, 4).reshape(n, 4*c, height//2, width//2)


def target_forward(task, p, x):
    """Trusted NumPy target execution; returns logits and final spatial map."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 3072:
        x = x.reshape(len(x), 3, 32, 32)
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        raise ValueError("CNN input must be NCHW3x32x32 or flattened3072 rows")
    p = {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}
    level = task["public"]["level"]
    if level == 0:
        h = _avgpool2(np.maximum(_conv2d(x, p["w1"], p["b1"]), 0))
        h = _avgpool2(np.maximum(_conv2d(h, p["w2"], p["b2"]), 0))
    else:
        u = _space_to_depth2(x)
        if level == 2:
            basis = np.asarray(task["public"]["constants"]["patch_basis"], dtype=np.float64)
            u = (u.transpose(0, 2, 3, 1)@basis).transpose(0, 3, 1, 2)
        h = np.maximum(_conv2d(u, p["w1"], p["b1"]), 0)
        h = h.reshape(len(x), 4, 8, 16, 16).mean(axis=1)
        u = _space_to_depth2(h)
        h = np.maximum(_conv2d(u, p["w2"], p["b2"]), 0)
        h = h.reshape(len(x), 4, 12, 8, 8).mean(axis=1)
    return np.amax(h, axis=(2, 3))@p["head"]+p["bias"], h


def generate(category, seed, level=1):
    if category != "transport" or type(level) is not int or level not in (0, 1, 2):
        raise ValueError("CNN transport requires categorytransport and level0/1/2")
    from . import cnn_common as common
    if level == 0:
        shapes = {"w1": [16, 3, 3, 3], "b1": [16], "w2": [48, 16, 3, 3],
                  "b2": [48], "head": [48, 2], "bias": [2]}
        forward, kind = WIDEN_FORWARD, "widened_conv2"
        description = "Transport the full learned donor function into a wider CNN at roughly the old heterogeneous target's parameter count. Preserve logits on image inputs, including natural photographs. Source and target use the displayed standard ReLU/average-pooling operations. Construct weights from the released donor, rather than fitting observed outputs."
    else:
        shapes = {"w1": [32, 12, 3, 3], "b1": [32], "w2": [48, 32, 3, 3],
                  "b2": [48], "head": [12, 2], "bias": [2]}
        forward, kind = (POLYPHASE_FORWARD if level == 1 else BASIS_FORWARD), "polyphase_conv2"
        description = "Transport the learned donor CNN into the specified image-sampling architecture while preserving its logits. The target moves 2x2 image phases into channels before each convolution and averages the four output phases after its ReLU. Every phase is retained. Follow the exact public phase order, convolution convention and zero-padding rules; no correspondence labels or kernel conversion are supplied."
        if level == 2:
            description += " The first packed image additionally passes through a fresh dense invertible channel basis, supplied publicly. Its row-vector convention is u_new=u@patch_basis; there is no offset."
    constants = {}
    if level == 2:
        rng = np.random.default_rng(int(seed)^0x9E3779B9)
        for _ in range(100):
            basis = np.eye(12)+rng.uniform(-.12, .12, (12, 12))
            singular = np.linalg.svd(basis, compute_uv=False)
            if singular[-1] > .5 and singular[0]/singular[-1] < 3:
                break
        else:
            raise RuntimeError("could not generate a well-conditioned packed-image basis")
        constants["patch_basis"] = basis
    target = {"kind": kind, "input_dim": 3072, "output_dim": 2,
              "input_shape": [3, 32, 32], "shapes": shapes, "forward": forward,
              "space_to_depth_definition": S2D_DEFINITION,
              "phase_order": "phase_y,phase_x,feature_channel"}
    return common.make_task(category, seed, level, target, constants, description)


def public_task(task):
    from . import cnn_common
    return cnn_common.public_task(task)


def source_arrays(task):
    from . import cnn_common
    return cnn_common.source_arrays(task)


def solution_shapes(task):
    from . import cnn_common
    return cnn_common.solution_shapes(task)


def from_solution(task, arrays):
    from . import cnn_common
    return cnn_common.from_solution(task, arrays)


def validate_submission(task, submission):
    from . import cnn_common
    return cnn_common.validate_submission(task, submission)


def forward_query(task, model, x, submission=None):
    from . import cnn_common
    return cnn_common.forward_query(task, model, x, submission, target_forward)


def oracle_recipe(task):
    """Public-only phase-coordinate substitution or exact positive duplication."""
    level = task["public"]["level"]
    if level == 0:
        return {"format": "weight-transfer-v1", "let": [], "params": {
            "w1": "np.tile(source['source_w1'],(2,1,1,1))",
            "b1": "np.tile(source['source_b1'],(2,))",
            "w2": "np.tile(source['source_w2'],(4,2,1,1))/2",
            "b2": "np.tile(source['source_b2'],(4,))",
            "head": "np.tile(source['source_head'],(4,1))/4",
            "bias": "source['source_bias']"}}
    lets = [
        ["phasey", "np.arange(4)//2"], ["phasex", "np.arange(4)%2"],
        ["iy", "2*(np.arange(3)[None,None,:]-1)+phasey[None,:,None]-phasey[:,None,None]+1"],
        ["ix", "2*(np.arange(3)[None,None,:]-1)+phasex[None,:,None]-phasex[:,None,None]+1"],
        ["ymask", "iy[:,:,:,None]==np.arange(3)[None,None,None,:]"],
        ["xmask", "ix[:,:,:,None]==np.arange(3)[None,None,None,:]"],
        ["mask", "ymask[:,:,:,None,:,None]*xmask[:,:,None,:,None,:]"],
        ["firstkernel", "np.reshape(np.sum(source['source_w1'][None,:,None,:,None,None,:,:]*mask[:,None,:,None,:,:,:,:],axis=(6,7)),(32,12,3,3))"],
        ["secondkernel", "np.reshape(np.sum(source['source_w2'][None,:,None,:,None,None,:,:]*mask[:,None,:,None,:,:,:,:],axis=(6,7)),(48,32,3,3))"],
    ]
    first = "firstkernel"
    if level == 2:
        lets += [["sv", "np.linalg.svd(source['patch_basis'],full_matrices=False)"],
                 ["inverse", "np.transpose(sv[2])@np.diag(1/sv[1])@np.transpose(sv[0])"],
                 ["inputrows", "np.reshape(np.transpose(firstkernel,(1,0,2,3)),(12,-1))"],
                 ["basisfolded", "np.transpose(np.reshape(inverse@inputrows,(12,32,3,3)),(1,0,2,3))"]]
        first = "basisfolded"
    return {"format": "weight-transfer-v1", "let": lets, "params": {
        "w1": first, "b1": "np.tile(source['source_b1'],(4,))",
        "w2": "secondkernel", "b2": "np.tile(source['source_b2'],(4,))",
        "head": "source['source_head']", "bias": "source['source_bias']"}}


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    from . import cnn_common
    return cnn_common.evaluate_common(task, submission, target_forward, exact=True)
