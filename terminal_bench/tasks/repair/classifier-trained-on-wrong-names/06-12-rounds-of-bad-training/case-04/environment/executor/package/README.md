# repair-relabel-depth-l4

Repair of a photo classifier whose head was fine-tuned for 12 epochs on merged labels (ladder repair-relabel-depth, level 4 of 4; the axis is the number of fine-tune epochs).

Instances: primary, fresh0 (development), fresh1, fresh2, fresh3, fresh4, fresh5, fresh6, fresh7, fresh8, fresh9, fresh10 (scoring). Each is graded alone.

Format: the hunt format read by the WEBench harness (`HuntAdapter`): `tests/private/bank.json`, `cell.json`, three npz files per instance, and the runtime under `tests/runtime`. The cell is `weight_hunt/cells/repair_relabel_depth.py`; it reads the level from the instance list and no environment variable. The container files of the legacy runner are not part of this package.

Built by `tasks_v5/repair_relabel_depth/build_packages.py`; qualification record in `tasks_v5/repair_relabel_depth/QUALIFICATION.md`.
