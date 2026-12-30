"""Verify that manifest scan and rollout construct the same initial actors."""
from functools import wraps
import json
import os
from pathlib import Path
import uuid


class SceneIdentityError(BaseException):
    """Abort the native expert scanner instead of silently skipping a mismatch."""


def install(base_task, operation, task_root):
    directory = Path(task_root) / 'initial_scene_records'
    directory.mkdir(parents=True, exist_ok=True)
    original_init = base_task._init_task_env_
    original_check = base_task.check_stable

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        self._scene_revision_seed = int(kwargs['seed'])
        return original_init(self, *args, **kwargs)

    @wraps(original_check)
    def check(self, *args, **kwargs):
        seed = self._scene_revision_seed
        snapshot = dict(seed=seed, actors=[dict(name=a.get_name(), p=a.get_pose().p.tolist(), q=a.get_pose().q.tolist())
            for a in self.scene.get_all_actors()])
        path = directory / ('seed_%d.json' % seed)
        if operation == 'build_manifest':
            temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            temp.write_text(json.dumps(snapshot, sort_keys=True, indent=2))
            try:
                try: os.link(temp, path)
                except FileExistsError:
                    if json.loads(path.read_text()) != snapshot:
                        raise SceneIdentityError('Scene changed on manifest retry for seed %d' % seed)
            finally: temp.unlink()
        else:
            if not path.exists() or json.loads(path.read_text()) != snapshot:
                raise SceneIdentityError('Manifest/evaluation initial scene mismatch for seed %d' % seed)
            print('[scene_revision] initial actors match manifest seed=%d' % seed, flush=True)
        return original_check(self, *args, **kwargs)

    base_task._init_task_env_ = initialize
    base_task.check_stable = check
