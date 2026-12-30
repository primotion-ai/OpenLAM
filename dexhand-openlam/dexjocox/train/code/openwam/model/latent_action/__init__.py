"""Latent-action adapters for fixed teacher representations."""

# Prefer this experiment's modules, then the shared OpenWAM runtime.
import os
__path__.append(os.path.join(os.environ["OPENWAM_MAIN"], "openwam/model/latent_action"))
