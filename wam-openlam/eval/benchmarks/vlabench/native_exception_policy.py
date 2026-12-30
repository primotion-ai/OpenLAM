"""Recognize specific native simulator exceptions skipped by official evaluate().

Unknown policy, transport, device and model errors still stop the fleet.
This does not change rendering, observations, actions or simulator randomness.
"""
import traceback

def exclusion_reason(exc,frames=None):
    if type(exc).__name__=='PhysicsError' and type(exc).__module__.startswith(('dm_control.','mujoco.')):
        return 'excluded_native_physics_error'
    if not isinstance(exc,IndexError):return None
    frames=traceback.extract_tb(exc.__traceback__) if frames is None else frames
    if any(f.filename.replace('\\','/').endswith('/dm_control/mujoco/engine.py')
           and f.name=='render' and 'segid2output[segimage]' in (f.line or '').replace(' ','') for f in frames):
        return 'excluded_native_segmentation_render_error'
    return None
