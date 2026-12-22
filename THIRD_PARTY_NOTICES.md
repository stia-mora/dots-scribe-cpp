# Third-Party Notices

This repository includes original source code released under the Apache License 2.0 (see [LICENSE](LICENSE)). The optional hour-scale long-audio speaker stitching pipeline (`dots_scribe.speaker_embeddings` and `dots_scribe.vbx`) incorporates algorithms and references pretrained weights from the following third-party open-source projects:

## 1. BUTSpeechFIT / VBx
- **Upstream:** https://github.com/BUTSpeechFIT/VBx
- **License:** Apache License 2.0
- **Usage:** The Variational Bayes x-vector clustering formulation (`vbx_cluster`, `PLDATransform`) in `src/dots_scribe/vbx.py` follows the algorithm published in:
  > Federico Landini, Ján Profant, Mireia Diez, and Lukáš Burget, *"Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: theory, implementation and analysis on standard tasks"*, Computer Speech & Language, 2022.

## 2. WeSpeaker (ResNet34-LM)
- **Upstream:** https://github.com/wenet-e2e/wespeaker
- **License:** Apache License 2.0 (architecture code)
- **Pretrained weights:** [`pyannote/wespeaker-voxceleb-resnet34-LM`](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) (CC-BY-4.0, downloaded separately at runtime by the user; not bundled in this repository)
- **Usage:** Pure-PyTorch ResNet34 + TSTP architecture in `src/dots_scribe/speaker_embeddings.py`.

## 3. pyannote-audio & `pyannote/speaker-diarization-community-1`
- **Upstream:** https://github.com/pyannote/pyannote-audio
- **License:** MIT License (code); [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) pretrained PLDA parameters (`plda/xvec_transform.npz`, `plda/plda.npz`) are distributed under CC-BY-4.0 (downloaded separately at runtime by the user; not bundled in this repository)
- **Usage:** Two-stage AHC (centroid linkage + Euclidean distance) + PLDA-VBx clustering workflow and PLDA setup transform in `src/dots_scribe/vbx.py`.

## Source acknowledgements and modifications

The following upstream snapshots document the license and attribution review.
The optional implementation integrates a PyTorch feature extractor, NumPy/SciPy
clustering, per-chunk speaker constraints and transcript stitching for dots.scribe.
The upstream models are separate downloads, governed by their own terms.
Both linked pyannote model cards specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
No third-party model weights are included in this distribution.

- [VBx](https://github.com/BUTSpeechFIT/VBx/blob/57466e6e245d5cdfe2e88ee6503702ace3ffdd03/VBx/VBx.py)
  and [pyannote's VBx module](https://github.com/pyannote/pyannote-audio/blob/1a22b0236c52fd3e20d41315e7b340cf5c623a52/src/pyannote/audio/utils/vbx.py)
  are covered by [Apache License 2.0](LICENSE). Copyright 2021 Lukas Burget, Mireia Diez.
  The pyannote revision history also credits P. Pálka and H. Bredin.
- [WeSpeaker ResNet](https://github.com/wenet-e2e/wespeaker/blob/9fecd6cb4f47475d01761d87c826298dff4ef18c/wespeaker/models/resnet.py)
  and [pooling layers](https://github.com/wenet-e2e/wespeaker/blob/9fecd6cb4f47475d01761d87c826298dff4ef18c/wespeaker/models/pooling_layers.py)
  are covered by [Apache License 2.0](LICENSE). Copyright (c) 2021 Shuai Wang,
  2022 Zhengyang Chen, 2023 Bing Han, 2024 Zhengyang Chen.

## pyannote.audio MIT notices

[Clustering](https://github.com/pyannote/pyannote-audio/blob/1a22b0236c52fd3e20d41315e7b340cf5c623a52/src/pyannote/audio/pipelines/clustering.py)

Copyright (c) 2021-2025 CNRS
Copyright (c) 2025- pyannoteAI

[WeSpeaker integration](https://github.com/pyannote/pyannote-audio/blob/1a22b0236c52fd3e20d41315e7b340cf5c623a52/src/pyannote/audio/models/embedding/wespeaker/__init__.py)

Copyright (c) 2023 CNRS

[Project license](https://github.com/pyannote/pyannote-audio/blob/1a22b0236c52fd3e20d41315e7b340cf5c623a52/LICENSE)

MIT License

Copyright (c) 2020 CNRS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
