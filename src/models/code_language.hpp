// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include "file2md_service.h"
#include <cstdint>
#include <string>
#include <vector>
namespace file2md {
// Magika standard_v3_3 features, using byte whitespace rather than Unicode.
std::vector<int32_t> CodeLanguageFeatures(const std::string &text);
// MinerU's guess_language_by_text semantics, including low-confidence fallback.
std::string ClassifyCodeLanguage(const std::string &text);
std::string ClassifyCodeLanguage(const std::string &text,
    SpacemiT::File2MDProvider provider, int threads);
}
