#pragma once
#include <string>
#include "file2md_types.hpp"
namespace file2md {
InputDocument ResolveInput(const std::string& source);
bool IsUrl(const std::string& value);
}
