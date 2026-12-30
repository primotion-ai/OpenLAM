"""Vendored upstream modeling code for the Cosmos3 backbone.

Import nothing from here at module scope elsewhere in openwam — the vendored
file imports ``diffusers`` eagerly, so it must only be reached through
``from_pretrained``-time lazy imports (CPU-CI safety). See the header of
``transformer_cosmos3.py`` for the upstream revision and import changes.
"""
