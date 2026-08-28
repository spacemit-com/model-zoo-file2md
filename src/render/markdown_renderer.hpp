#pragma once
#include <string>
#include "file2md_types.hpp"
namespace file2md {
class MarkdownRenderer { public: std::string Render(const DocumentIR& document) const; };
}
