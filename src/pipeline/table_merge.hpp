#pragma once
#include "file2md_types.hpp"

namespace file2md {
bool IsTableContinuationText(const std::string &text);
void MergeReferenceTables(DocumentIR &document);
} // namespace file2md
