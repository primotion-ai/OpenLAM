"""Initialize independent camera projections from the same parameters."""

CAMERA_TEACHER_HEADS = {
    "base_0_rgb": "lam_proj_base",
    "right_wrist_0_rgb": "lam_proj_right",
    "left_wrist_0_rgb": "lam_proj_left",
}
PROJECTION_MODES = ("shared", "independent")


def teacher_heads(projection):
    if projection == "shared":
        return ("lam_proj",)
    if projection == "independent":
        return tuple(CAMERA_TEACHER_HEADS.values())
    raise ValueError(f"Unknown projection mode {projection!r}")


def install_teacher_heads(model, projection, in_dim, out_dim, rngs):
    """Consume the same single Linear initialization in both modes.

    Splitting and merging NNX graph state creates independent Param objects
    with the same numerical initial values. Subsequent layers see the same RNG
    state and the three copied parameter subtrees have separate optimizer slots.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx

    heads = teacher_heads(projection)
    template = nnx.Linear(in_dim, out_dim, rngs=rngs)
    setattr(model, heads[0], template)
    if len(heads) > 1:
        graph, state = nnx.split(template)
        for name in heads[1:]:
            clone = nnx.merge(graph, jax.tree.map(jnp.copy, state))
            if (
                clone is template
                or clone.kernel is template.kernel
                or clone.bias is template.bias
            ):
                raise RuntimeError("Independent projection has aliased NNX parameters")
            setattr(model, name, clone)
