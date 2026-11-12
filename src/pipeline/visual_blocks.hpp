// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include "file2md_types.hpp"
namespace file2md {
// MinerU visual_magic_model_utils: associate captions/notes before paragraph
// merging. Distances in the private IR are pixels; upstream uses PDF points.
void GroupReferenceVisualBlocks(PageIR &page, double scale);
}
