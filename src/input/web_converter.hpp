#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace file2md {

struct WebImage {
  std::string url;
  std::string alt;
  std::filesystem::path local_path;
};

struct WebDocument {
  std::string markdown;
  std::vector<WebImage> images;
};

using WebProgressFn = std::function<void(
    const std::string &stage, double percentage, int current, int total)>;

bool LooksLikeWebChallenge(const std::string &html);
WebDocument FetchAndConvertWeb(const std::string &url,
                               const std::filesystem::path &work_dir,
                               const WebProgressFn &progress = {});
std::optional<std::filesystem::path>
TryDownloadDirectUrl(const std::string &url,
                     const std::filesystem::path &work_dir);

} // namespace file2md
