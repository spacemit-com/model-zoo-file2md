#pragma once
#include <string>

namespace file2md {
// Format the escaped <eq> objects produced by native table recognition.
// Middle JSON retains the original tags, as in the Python reference.
std::string FormatReferenceTableEquations(const std::string &html);
}
