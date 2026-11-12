// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include <string>

namespace file2md {
// Private equivalent of MinerU's fast-langdetect 0.2.5 detect_language().
std::string DetectTextLanguage(const std::string &text);
}
