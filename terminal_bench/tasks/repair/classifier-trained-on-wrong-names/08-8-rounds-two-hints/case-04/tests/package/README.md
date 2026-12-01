# repair-relabel-hints-l2

Hint ladder repair-relabel-hints, level 2 of 3 (ladder N13 of `plan/BOUNDARY_TASKS_ROUND3_V2_20261118.md`): `repair-relabel-depth-l3` with 2 hint sentences added to the statement, right after the FAULT paragraph. Level 0 of the ladder is `repair-relabel-depth-l3` itself.

Instances: primary, fresh0 (development), fresh1, fresh2, fresh3, fresh4, fresh5, fresh6, fresh7, fresh8, fresh9, fresh10 (scoring). Each is graded alone. The arrays, the instance facts, the grader and the gate are those of `repair-relabel-depth-l3` (the npz files under `tests/private` are hard links to its files).

Format: the hunt format read by the WEBench harness (`HuntAdapter`). The cell `weight_hunt/cells/repair_relabel_depth.py` is the family cell with the hint option; it reads the hint level from the instance list (`meta.hint_level`).

Built by `tasks_v5/repair_relabel_depth/build_hint_packages.py`; the hint sentences were checked by `hint_facts.py`; qualification record in `tasks_v5/repair_relabel_depth/QUALIFICATION.md` (section "Round 3: N13 repair-relabel-hints").
