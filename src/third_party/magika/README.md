Magika `standard_v3_3`, as installed by the reference MinerU environment.

Upstream: https://github.com/google/magika (Apache-2.0; see LICENSE).
The ONNX model SHA256 is
`924a8841fd3b9b94a115a6a844d70a4d2db94587bbf73007f57eed8fd3ab916a`.

The native implementation in `src/models/code_language.cpp` ports the byte
feature extraction, label ordering, overwrite map and high-confidence thresholds
from Magika. It applies MinerU's final unknown-to-txt mapping. The model and its
configuration are embedded by CMake, so code classification needs no Python
runtime or external package resources. CPU inference is currently validated;
SpacemiT EP session scheduling remains separate work.
