#pragma once
#include <filesystem>
#include <string>
namespace file2md {
std::string ConvertTextDirect(const std::filesystem::path &path);
std::string ConvertXlsDirect(const std::filesystem::path &path);
std::string ConvertXlsxDirect(const std::filesystem::path &path);
} // namespace file2md
