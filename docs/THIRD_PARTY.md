# Source provenance and third-party notices

The OpenLAM V5 implementation uses the project's latent action Transformer lineage, including earlier InterAct-plus and upstream_interveneact research code. Preserve applicable upstream attribution when incorporating these components. The encoder and decoder are adapted from the training implementation shared by the four continuous models. Unused research heads and cluster-specific launchers are omitted.

- The Gaussian latent-action design builds on [AdaWorld](https://github.com/Little-Podi/AdaWorld/tree/fe3701e607d025376b54aad28d04121f592ddbb3/lam), Gao et al., *AdaWorld: Learning Adaptable World Models with Latent Actions*. The [upstream license](notices/AdaWorld-LICENSE.txt) is included.
- [Wan2.2](https://github.com/Wan-Video/Wan2.2) modules in [native](../wm-openlam/native/) retain the original copyright headers and [license](../wm-openlam/native/LICENSE.txt). They were extracted from the project's pinned Wan runtime at upstream revision `1ea34ff`, packaged as a local module and adapted for weight-only VAE loading. OpenLAM adds action conditioning, command heads, motion supervision and a PyTorch attention adapter. The <a href="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B"><img src="assets/huggingface.svg" alt="Hugging Face" width="21" align="absmiddle"> Wan model</a> is obtained separately.
- The LARY adapter uses [LARYBench](https://github.com/meituan-longcat/LARYBench/tree/e7feaf1b72921ee2c34e489adb0f45faf356ecee) as an external dependency. It preserves its split definitions and uses the normalization statistics from the OpenLAM evaluation protocol.
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) provides the backbone for the world action and hand policies. The adaptation adds a latent action stream and joint sampling. [OpenWAM license](notices/OpenWAM-LICENSE.txt)
- [openpi](https://github.com/Physical-Intelligence/openpi) provides the π0.5 backbone and training interfaces. The OpenLAM variant adds per-camera projections and a joint training objective. [openpi license](notices/openpi-LICENSE.txt)
- The project page includes [Octicons](site/assets/icons/octicons-LICENSE.txt) and [institution marks](site/assets/institutions/collection-license.txt).
- The arXiv icon comes from [Simple Icons](https://github.com/simple-icons/simple-icons/blob/develop/icons/arxiv.svg).
- [Data providers](DATASETS.md) manage access and usage terms for their own data. This repository does not redistribute the training data.

The third-party license files apply to their respective components. A project-wide license and model-weight terms have not been specified in this revision.
