#pragma once
#include "file2md_types.hpp"

namespace file2md {
std::string NormalizeReferenceFormulaTag(const std::string &text);
void OptimizeReferenceFormulaNumbers(PageIR &page);
}
