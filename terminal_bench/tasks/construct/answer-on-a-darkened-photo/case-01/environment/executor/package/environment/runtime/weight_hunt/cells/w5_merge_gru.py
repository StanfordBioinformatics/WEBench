"""Cell w5_merge_gru (WEB round 5b, operation MERGE, sequence domain).

STATUS: NOT VALID / NOT FIELDED (see w5_merge_gru_CALIBRATION.md): the one-step baseline is too close to the gate.

Two GRU(8->32)+Linear sources, each trained (high-gain init, early stopped) on its own public long-sequence law
(A: i.i.d. tokens, target = nonlinear function of three leaky counters; B: 4-regime switching HMM, target = filtered
regime level), must be merged into ONE GRU(16->48)+Linear(48->2) (task A on input channels 0..7 / output 0, task B on
channels 8..15 / output 1) that reproduces each source on its own law over full T=256 rollouts. 48 < 32+32, so block
stacking (an exact merge at 64 units) is impossible. Graded per task on private law sequences: nRMSE over all steps and
over the late window 192..255; primary + 10 fresh (independently trained sources, new laws) + wrong-source.

Reference (`reference_recipe`, reusable, reads only source[...]): in-recipe law samples (hash pseudo-randomness,
regime chain via a triangular-matrix cumulative sum), source rollouts, unit sharing by importance (16 shared units),
per-unit Gauss-Newton one-step fit, then 5 rounds of collocation: Adam on the latent student trajectories of both
tasks (all 96 steps in parallel; dynamics-consistency + output-match objective), alternated with per-unit Gauss-Newton
refits of all 48 units to the current trajectories; least-squares heads. No back-propagation through time.
Implementation: _w5_merge_gru_lib.py.
"""
from __future__ import annotations

from . import _w5_merge_gru_lib as LIB

CELL = "w5_merge_gru"
OPERATION = "merge"
DOMAIN = "sequence"
VARIANT = "standard"
SUMMARY = ("Merge two GRU(8->32) sequence models, each trained on its own public long-sequence law (leaky counters; "
           "regime-switching HMM), into ONE GRU(16->48) with two heads (48 < 64 units: no stacking) that reproduces both "
           "sources over full T=256 rollouts.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given two small recurrent networks (GRUs with 32 hidden units), each trained on its own public "
         "synthetic sequence law. Write a reusable `weight-transfer-v1` recipe that builds ONE GRU with 48 hidden units "
         "and two output heads that reproduces source A on law-A sequences and source B on law-B sequences over full "
         "256-step rollouts; it is graded per task (all steps and the late window) on private law sequences for this "
         "instance, on 10 fresh instances and on a wrong-source control.")


def build_bank(seed, workdir):
    return LIB.build_bank(CELL, seed, workdir)


def load_instance(raw, workdir):
    return LIB.Inst(raw, workdir)


def public(inst):
    return LIB.public(inst, LIB.instance_gates(inst))


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(LIB.TGT_SHAPES)


def count_inputs(inst, inputs):
    return len(LIB.parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    return LIB.run_model(inst, model, inputs, params)


def evaluate(inst, params):
    return LIB.evaluate(inst, params)


def reference_params(inst):
    return inst.reference()


def reference_recipe(inst=None):
    return LIB.build_reference_recipe()


def baselines(inst):
    return LIB.all_baselines(inst)


def calibrate(seeds, workdir):
    return LIB.calibrate(CELL, seeds, workdir)
