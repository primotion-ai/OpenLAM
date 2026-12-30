"""Local training state only. EMA policy exports use a separate directory."""

import hashlib
import json
import tempfile
from pathlib import Path

import jax
import orbax.checkpoint as ocp


def signature(tree):
    items, _ = jax.tree_util.tree_flatten_with_path(tree)
    fields = [[jax.tree_util.keystr(path), list(x.shape), str(x.dtype)] for path, x in items]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def save_training(root, state, contract):
    step = int(state.step)
    target = (Path(root) / f"update_{step:08d}").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "snapshot"
        folder.mkdir()
        with ocp.PyTreeCheckpointer() as saver:
            saver.save(folder / "arrays", jax.tree.leaves(state))
        record = dict(step=step, contract=contract, leaf_signature=signature(state))
        (folder / "state.json").write_text(json.dumps(record, allow_nan=False, indent=2))
        folder.rename(target)
    return target


def restore_training(folder, abstract, layout, contract):
    folder = Path(folder).resolve()
    record = json.loads((folder / "state.json").read_text())
    if record["contract"] != json.loads(json.dumps(contract)) or record[
        "leaf_signature"
    ] != signature(abstract):
        raise ValueError(
            "Resume requires the same model, optimizer, device count, data and training recipe"
        )
    template, tree = jax.tree.flatten(abstract)
    args = ocp.checkpoint_utils.construct_restore_args(template, jax.tree.leaves(layout))
    with ocp.PyTreeCheckpointer() as loader:
        values = loader.restore(
            folder / "arrays", args=ocp.args.PyTreeRestore(item=template, restore_args=args)
        )
    state = jax.tree.unflatten(tree, values)
    if signature(state) != signature(abstract) or int(state.step) != record["step"]:
        raise ValueError("Incomplete training state restore")
    return state
