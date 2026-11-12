// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include <filesystem>

namespace file2md {
// Match MinerU's image input contract: RGB -> JPEG quality 95, 4:4:4 -> PDF.
std::filesystem::path PrepareReferenceImagePdf(
    const std::filesystem::path &source,
    const std::filesystem::path &work_directory,int dpi);
}
