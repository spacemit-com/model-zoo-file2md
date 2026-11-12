// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "input/web_converter.hpp"

#include <curl/curl.h>
#include <libxml/HTMLparser.h>
#include <libxml/tree.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace file2md {
namespace fs = std::filesystem;

namespace {

struct Downloaded {
  std::string body;
  std::string content_type;
};

void EnsureCurl() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
      throw std::runtime_error("curl initialization failed");
    }
  });
}

std::string Lower(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value;
}

std::string Trim(std::string value) {
  auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
  value.erase(value.begin(),
              std::find_if(value.begin(), value.end(),
                           [&](unsigned char ch) { return !is_space(ch); }));
  value.erase(std::find_if(value.rbegin(), value.rend(),
                           [&](unsigned char ch) { return !is_space(ch); })
                  .base(),
              value.end());
  return value;
}

std::string NormalizeMarkdown(std::string value) {
  // HTML commonly uses non-breaking spaces for indentation. Normalize them
  // outside fenced code while preserving code contents and indentation.
  const std::string nbsp = {char(0xC2), char(0xA0)};
  for (size_t position = 0;
       (position = value.find(nbsp, position)) != std::string::npos;)
    value.replace(position, nbsp.size(), " ");
  std::string output;
  bool fenced = false;
  size_t line_start = 0;
  while (line_start <= value.size()) {
    const auto line_end = value.find('\n', line_start);
    std::string line = value.substr(
        line_start, line_end == std::string::npos ? std::string::npos
                                                  : line_end - line_start);
    if (!fenced)
      line = Trim(std::move(line));
    if (!line.empty() || fenced)
      output += line;
    output.push_back('\n');
    const auto marker = Trim(line);
    if (marker.rfind("```", 0) == 0)
      fenced = !fenced;
    if (line_end == std::string::npos)
      break;
    line_start = line_end + 1;
  }
  while (output.find("\n\n\n") != std::string::npos)
    output.replace(output.find("\n\n\n"), 3, "\n\n");
  return Trim(std::move(output));
}

size_t AppendString(char *data, size_t size, size_t count, void *opaque) {
  auto *value = static_cast<std::string *>(opaque);
  value->append(data, size * count);
  return size * count;
}

size_t AppendFile(char *data, size_t size, size_t count, void *opaque) {
  auto *output = static_cast<std::FILE *>(opaque);
  return std::fwrite(data, size, count, output);
}

std::string ShellQuote(const std::string &value) {
  std::string quoted = "'";
  for (char ch : value) {
    if (ch == '\'')
      quoted += "'\\''";
    else
      quoted.push_back(ch);
  }
  quoted.push_back('\'');
  return quoted;
}

Downloaded Download(const std::string &url) {
  EnsureCurl();
  CURL *curl = curl_easy_init();
  if (!curl)
    throw std::runtime_error("curl initialization failed");
  Downloaded result;
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
  curl_easy_setopt(
      curl, CURLOPT_USERAGENT,
      "Mozilla/5.0 (X11; Linux) AppleWebKit/537.36 Chrome/131 Safari/537.36");
  curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, AppendString);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &result.body);
  CURLcode code = CURLE_OK;
  long status = 0;
  for (int attempt = 0; attempt < 5; ++attempt) {
    result.body.clear();
    status = 0;
    code = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    if (code == CURLE_OK && status >= 200 && status < 300)
      break;
    if (attempt < 4)
      std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));
  }
  char *content_type = nullptr;
  curl_easy_getinfo(curl, CURLINFO_CONTENT_TYPE, &content_type);
  result.content_type = content_type ? Lower(content_type) : std::string{};
  const auto error =
      code == CURLE_OK ? std::string{} : curl_easy_strerror(code);
  curl_easy_cleanup(curl);
  if (code != CURLE_OK) {
    throw std::runtime_error("Unable to download " + url + ": " + error);
  }
  if (status < 200 || status >= 300) {
    throw std::runtime_error("Unable to download " + url + ": HTTP " +
                             std::to_string(status));
  }
  return result;
}

std::string AbsUrl(const std::string &base, const std::string &source) {
  if (source.rfind("http://", 0) == 0 || source.rfind("https://", 0) == 0)
    return source;
  if (source.rfind("//", 0) == 0)
    return base.substr(0, base.find(':')) + ":" + source;
  // Fragment-only links are relative to the current document, not to the
  // containing directory.  Treating "#section" as a path used to turn
  // /article/details/118282360#section into /article/details/#section.
  if (!source.empty() && source.front() == '#')
    return base.substr(0, base.find_first_of("?#")) + source;
  if (!source.empty() && source.front() == '?')
    return base.substr(0, base.find_first_of("?#")) + source;
  const auto scheme = base.find("://");
  const auto slash =
      base.find('/', scheme == std::string::npos ? 0 : scheme + 3);
  const std::string origin =
      slash == std::string::npos ? base : base.substr(0, slash);
  if (!source.empty() && source.front() == '/')
    return origin + source;
  const auto last = base.find_last_of('/');
  return base.substr(0, last == std::string::npos ? base.size() : last + 1) +
         source;
}

std::string ExtensionFor(const std::string &url,
                         const std::string &content_type) {
  const auto clean = url.substr(0, url.find_first_of("?#"));
  auto extension = fs::path(clean).extension().string();
  if (!extension.empty() && extension.size() <= 8)
    return extension;
  if (content_type.find("pdf") != std::string::npos)
    return ".pdf";
  if (content_type.find("png") != std::string::npos)
    return ".png";
  if (content_type.find("webp") != std::string::npos)
    return ".webp";
  if (content_type.find("gif") != std::string::npos)
    return ".gif";
  if (content_type.find("svg") != std::string::npos)
    return ".svg";
  if (content_type.find("jpeg") != std::string::npos ||
      content_type.find("jpg") != std::string::npos)
    return ".jpg";
  if (content_type.find("spreadsheet") != std::string::npos)
    return ".xlsx";
  if (content_type.find("word") != std::string::npos)
    return ".docx";
  if (content_type.find("presentation") != std::string::npos)
    return ".pptx";
  return ".bin";
}

bool LooksLikeHtml(const Downloaded &value) {
  const auto type = Lower(value.content_type);
  if (type.find("text/html") != std::string::npos ||
      type.find("application/xhtml") != std::string::npos)
    return true;
  const auto sample = Lower(
      Trim(value.body.substr(0, std::min<size_t>(value.body.size(), 512))));
  return sample.rfind("<!doctype html", 0) == 0 ||
         sample.rfind("<html", 0) == 0;
}

fs::path CachedHtmlPath(const fs::path &work_dir) {
  return work_dir / "downloaded.html";
}

std::optional<std::string> ReadCachedHtml(const fs::path &work_dir) {
  const auto path = CachedHtmlPath(work_dir);
  if (!fs::is_regular_file(path))
    return std::nullopt;
  std::ifstream input(path, std::ios::binary);
  std::string html((std::istreambuf_iterator<char>(input)), {});
  return html.empty() ? std::nullopt
                      : std::optional<std::string>(std::move(html));
}

void WriteCachedHtml(const fs::path &work_dir, const std::string &html) {
  fs::create_directories(work_dir);
  std::ofstream output(CachedHtmlPath(work_dir), std::ios::binary);
  output.write(html.data(), static_cast<std::streamsize>(html.size()));
}

std::optional<std::string> ChromiumDom(const std::string &url,
                                       const fs::path &work_dir) {
  std::string executable;
  for (const auto &candidate :
       {"chromium", "chromium-browser", "/usr/bin/chromium"}) {
    const std::string check =
        "command -v " + ShellQuote(candidate) + " >/dev/null 2>&1";
    if (std::system(check.c_str()) == 0) {
      executable = candidate;
      break;
    }
  }
  if (executable.empty())
    return std::nullopt;
  const auto output_path = work_dir / "dom.html";
  const auto profile_path =
      work_dir /
      ("chromium-profile-" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(work_dir);
  const std::string command =
      "timeout --signal=KILL 30s " + ShellQuote(executable) +
      " --headless --no-sandbox --disable-gpu --disable-dev-shm-usage"
      " --user-data-dir=" + ShellQuote(profile_path.string()) +
      " --user-agent=" +
      ShellQuote("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                 "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36") +
      " --window-size=1920,1080 --lang=zh-CN,zh"
      " --disable-blink-features=AutomationControlled "
      "--virtual-time-budget=8000"
      " --run-all-compositor-stages-before-draw --dump-dom " +
      ShellQuote(url) + " >" + ShellQuote(output_path.string()) +
      " 2>/dev/null";
  if (std::system(command.c_str()) != 0 || !fs::is_regular_file(output_path))
    return std::nullopt;
  std::ifstream input(output_path, std::ios::binary);
  std::string html((std::istreambuf_iterator<char>(input)), {});
  return html.empty() ? std::nullopt
                      : std::optional<std::string>(std::move(html));
}

std::string Attribute(xmlNodePtr node, const char *name) {
  auto *value = xmlGetProp(node, reinterpret_cast<const xmlChar *>(name));
  if (!value)
    return {};
  std::string result(reinterpret_cast<const char *>(value));
  xmlFree(value);
  return result;
}

size_t TextLength(xmlNodePtr node) {
  auto *value = xmlNodeGetContent(node);
  if (!value)
    return 0;
  const size_t length = xmlStrlen(value);
  xmlFree(value);
  return length;
}

xmlNodePtr FindContentRoot(xmlNodePtr root) {
  static const std::vector<std::string> markers = {
      "content_views",     "blog-content-box", "article_content",
      "article-content",   "articlecontent",   "post-content",
      "post_content",      "postbody",         "post-body",
      "cnblogs_post_body", "blogpost-body",    "markdown-body",
      "entry-content",     "mw-content-text",  "topics",
      "post-detail",       "postdetail"};
  xmlNodePtr best = nullptr;
  int best_priority = 0;
  size_t best_length = 0;
  std::function<void(xmlNodePtr)> visit = [&](xmlNodePtr node) {
    for (auto *current = node; current; current = current->next) {
      if (current->type != XML_ELEMENT_NODE)
        continue;
      const std::string name =
          Lower(reinterpret_cast<const char *>(current->name));
      const std::string identity =
          Lower(Attribute(current, "id") + " " + Attribute(current, "class"));
      int priority = 0;
      for (const auto &marker : markers) {
        if (identity.find(marker) != std::string::npos) {
          priority = 3;
          break;
        }
      }
      if (priority == 0 && name == "article")
        priority = 2;
      if (priority == 0 && name == "main")
        priority = 1;
      if (priority > 0) {
        const size_t length = TextLength(current);
        // Prefer the smallest complete content container at the same
        // priority. Outer wrappers commonly include author/recommendation
        // chrome; Python MinerU applies the same compact-container rule.
        if (length < 200)
          continue;
        if (priority > best_priority ||
            (priority == best_priority &&
             (best == nullptr || length < best_length))) {
          best = current;
          best_priority = priority;
          best_length = length;
        }
      }
      visit(current->children);
    }
  };
  visit(root);
  return best ? best : root;
}

bool HasUsableServerContent(const std::string &html, const std::string &url) {
  htmlDocPtr document = htmlReadMemory(
      html.data(), static_cast<int>(html.size()), url.c_str(), "UTF-8",
      HTML_PARSE_RECOVER | HTML_PARSE_NOERROR | HTML_PARSE_NOWARNING |
          HTML_PARSE_NONET);
  if (!document)
    return false;
  auto *root = xmlDocGetRootElement(document);
  auto *content = root ? FindContentRoot(root) : nullptr;
  const bool usable = content && content != root && TextLength(content) >= 500;
  xmlFreeDoc(document);
  return usable;
}

std::string FirstHeading(xmlNodePtr root) {
  std::string heading;
  std::function<void(xmlNodePtr)> visit = [&](xmlNodePtr node) {
    for (auto *current = node; current && heading.empty();
         current = current->next) {
      if (current->type == XML_ELEMENT_NODE &&
          !xmlStrcasecmp(current->name, BAD_CAST "h1")) {
        auto *value = xmlNodeGetContent(current);
        if (value) {
          heading = Trim(reinterpret_cast<const char *>(value));
          xmlFree(value);
        }
        return;
      }
      visit(current->children);
    }
  };
  visit(root);
  return heading;
}

std::string PreferredArticleHeading(xmlNodePtr root) {
  std::string heading;
  static const std::vector<std::pair<std::string, std::string>> selectors = {
      {"id", "articleContentId"}, {"class", "title-article"},
      {"class", "article-title"}, {"class", "post-title"},
      {"class", "entry-title"},   {"class", "postTitle"}};
  std::function<void(xmlNodePtr)> visit = [&](xmlNodePtr node) {
    for (auto *current = node; current && heading.empty();
         current = current->next) {
      if (current->type == XML_ELEMENT_NODE &&
          !xmlStrcasecmp(current->name, BAD_CAST "h1")) {
        for (const auto &[attribute, expected] : selectors) {
          const auto value = Attribute(current, attribute.c_str());
          if (value == expected) {
            auto *text = xmlNodeGetContent(current);
            if (text) {
              heading = Trim(reinterpret_cast<const char *>(text));
              xmlFree(text);
            }
            return;
          }
        }
      }
      visit(current->children);
    }
  };
  visit(root);
  return heading;
}

std::string CleanPageTitle(std::string title) {
  title = Trim(std::move(title));
  for (const auto &separator : {std::string(" | "), std::string(" |"),
                                std::string(" — "), std::string(" – "),
                                std::string(" - "), std::string(" -"),
                                std::string("_"), std::string("|")}) {
    const auto position = title.find(separator);
    if (position != std::string::npos && position >= 4) {
      title.resize(position);
      break;
    }
  }
  return Trim(std::move(title));
}

std::string DocumentTitle(xmlNodePtr root) {
  auto heading = PreferredArticleHeading(root);
  if (heading.empty())
    heading = FirstHeading(root);
  if (!heading.empty())
    return heading;
  std::string title;
  std::function<void(xmlNodePtr)> visit = [&](xmlNodePtr node) {
    for (auto *current = node; current && title.empty();
         current = current->next) {
      if (current->type == XML_ELEMENT_NODE &&
          !xmlStrcasecmp(current->name, BAD_CAST "title")) {
        auto *value = xmlNodeGetContent(current);
        if (value) {
          title = CleanPageTitle(reinterpret_cast<const char *>(value));
          xmlFree(value);
        }
        return;
      }
      visit(current->children);
    }
  };
  visit(root);
  return title;
}

void Newline(std::string &output) {
  if (output.empty() || output.back() == '\n')
    return;
  output.push_back('\n');
}

void AppendInlineText(xmlNodePtr node, std::string &output) {
  for (auto *current = node; current; current = current->next) {
    if (current->type == XML_TEXT_NODE) {
      const auto *text = reinterpret_cast<const char *>(current->content);
      if (!text)
        continue;
      std::string value(text);
      std::replace(value.begin(), value.end(), '\r', ' ');
      std::replace(value.begin(), value.end(), '\n', ' ');
      output += value;
      continue;
    }
    if (current->type != XML_ELEMENT_NODE)
      continue;
    const auto name = Lower(reinterpret_cast<const char *>(current->name));
    if (name == "script" || name == "style" || name == "noscript")
      continue;
    const auto before = output.size();
    AppendInlineText(current->children, output);
    if ((name == "strong" || name == "b") && output.size() > before) {
      output.insert(before, "**");
      output += "**";
    } else if ((name == "em" || name == "i") && output.size() > before) {
      output.insert(before, "*");
      output += "*";
    } else if (name == "code" && output.size() > before) {
      output.insert(before, "`");
      output += "`";
    }
  }
}

std::string TableCellText(xmlNodePtr cell) {
  auto *value = xmlNodeGetContent(cell);
  if (!value)
    return {};
  std::string text(reinterpret_cast<const char *>(value));
  xmlFree(value);
  std::replace(text.begin(), text.end(), '\r', ' ');
  std::replace(text.begin(), text.end(), '\n', ' ');
  std::string compact;
  bool previous_space = false;
  for (unsigned char ch : text) {
    if (std::isspace(ch)) {
      if (!previous_space)
        compact.push_back(' ');
      previous_space = true;
    } else {
      compact.push_back(static_cast<char>(ch));
      previous_space = false;
    }
  }
  compact = Trim(std::move(compact));
  std::string escaped;
  for (char ch : compact) {
    if (ch == '|')
      escaped += "\\|";
    else
      escaped.push_back(ch);
  }
  return escaped;
}

void CollectTableRows(xmlNodePtr node,
                      std::vector<std::vector<std::string>> &rows) {
  for (auto *current = node; current; current = current->next) {
    if (current->type != XML_ELEMENT_NODE)
      continue;
    const auto name = Lower(reinterpret_cast<const char *>(current->name));
    if (name == "tr") {
      std::vector<std::string> row;
      for (auto *cell = current->children; cell; cell = cell->next) {
        if (cell->type != XML_ELEMENT_NODE)
          continue;
        const auto cell_name =
            Lower(reinterpret_cast<const char *>(cell->name));
        if (cell_name == "th" || cell_name == "td")
          row.push_back(TableCellText(cell));
      }
      if (!row.empty())
        rows.push_back(std::move(row));
      continue;
    }
    CollectTableRows(current->children, rows);
  }
}

bool RenderTable(xmlNodePtr table, std::string &output) {
  const auto identity = Lower(Attribute(table, "id") + " " +
                              Attribute(table, "class"));
  for (const auto &hint : {std::string("navbox"), std::string("sidebar"),
                           std::string("navigation"), std::string("metadata"),
                           std::string("infobox"), std::string("advert")}) {
    if (identity.find(hint) != std::string::npos)
      return false;
  }
  std::vector<std::vector<std::string>> rows;
  CollectTableRows(table->children, rows);
  rows.erase(std::remove_if(rows.begin(), rows.end(),
                            [](const auto &row) {
                              return std::all_of(row.begin(), row.end(),
                                                 [](const auto &cell) {
                                                   return cell.empty();
                                                 });
                            }),
             rows.end());
  if (rows.empty())
    return false;
  size_t columns = 0;
  for (const auto &row : rows)
    columns = std::max(columns, row.size());
  // Single-column tables are generally layout/navigation containers.
  if (columns < 2)
    return false;
  for (auto &row : rows)
    row.resize(columns);
  Newline(output);
  output += "| ";
  for (size_t i = 0; i < columns; ++i) {
    if (i)
      output += " | ";
    output += rows.front()[i];
  }
  output += " |\n| ";
  for (size_t i = 0; i < columns; ++i) {
    if (i)
      output += " | ";
    output += "---";
  }
  output += " |\n";
  for (size_t row_index = 1; row_index < rows.size(); ++row_index) {
    output += "| ";
    for (size_t i = 0; i < columns; ++i) {
      if (i)
        output += " | ";
      output += rows[row_index][i];
    }
    output += " |\n";
  }
  output.push_back('\n');
  return true;
}

bool IsContentImage(xmlNodePtr image) {
  std::string source = Attribute(image, "src");
  if (source.empty())
    source = Attribute(image, "data-src");
  if (source.empty())
    source = Attribute(image, "data-original");
  if (source.empty() || source.rfind("data:", 0) == 0)
    return false;
  const auto width = Attribute(image, "width"), height = Attribute(image, "height");
  if (!width.empty() && !height.empty()) {
    try {
      if (std::stoi(width) < 64 && std::stoi(height) < 64)
        return false;
    } catch (...) {
    }
  }
  const auto hints = Lower(source + " " + Attribute(image, "alt") + " " +
                           Attribute(image, "class") + " " +
                           Attribute(image, "id"));
  for (const auto &hint : {std::string("logo"), std::string("icon"),
                           std::string("avatar"), std::string("emoji"),
                           std::string("sprite"), std::string("spacer"),
                           std::string("pixel"), std::string("badge"),
                           std::string("button"), std::string("arrow")})
    if (hints.find(hint) != std::string::npos)
      return false;
  return true;
}

bool LooksLikeLatexImage(const std::string &source, const std::string &alt) {
  const auto hint = Lower(source);
  if (!alt.empty() &&
      (hint.find("latex") != std::string::npos ||
       hint.find("/eq") != std::string::npos ||
       hint.find("tex=") != std::string::npos ||
       hint.find("math") != std::string::npos))
    return true;
  return alt.find('\\') != std::string::npos ||
         alt.find("^{") != std::string::npos ||
         alt.find("_{") != std::string::npos;
}

void RenderNode(xmlNodePtr node, const std::string &base_url,
                std::string &output, std::vector<WebImage> &images) {
  for (auto *current = node; current; current = current->next) {
    if (current->type == XML_TEXT_NODE) {
      const auto *text = reinterpret_cast<const char *>(current->content);
      if (text) {
        std::string value(text);
        std::replace(value.begin(), value.end(), '\r', ' ');
        std::replace(value.begin(), value.end(), '\n', ' ');
        output += value;
      }
      continue;
    }
    if (current->type != XML_ELEMENT_NODE)
      continue;
    const std::string name =
        Lower(reinterpret_cast<const char *>(current->name));
    if (name == "script" || name == "style" || name == "noscript")
      continue;
    if (name == "table" && RenderTable(current, output))
      continue;
    if (name == "img") {
      auto source = Attribute(current, "src");
      if (source.empty())
        source = Attribute(current, "data-src");
      if (source.empty())
        source = Attribute(current, "data-original");
      const auto alternative = Attribute(current, "alt");
      const auto classes = Lower(Attribute(current, "class"));
      if (!alternative.empty() &&
          (classes.find("mathcode") != std::string::npos ||
           LooksLikeLatexImage(source, alternative))) {
        output += "$" + alternative + "$";
        continue;
      }
      if (IsContentImage(current)) {
        const auto index = images.size();
        images.push_back({AbsUrl(base_url, source), alternative, {}});
        output += "{{FILE2MD_WEB_IMAGE_" + std::to_string(index) + "}}";
      }
      continue;
    }
    if (name == "pre") {
      std::string language;
      for (auto *child = current->children; child; child = child->next) {
        if (child->type != XML_ELEMENT_NODE ||
            Lower(reinterpret_cast<const char *>(child->name)) != "code")
          continue;
        const auto classes = Lower(Attribute(child, "class"));
        for (const auto &prefix :
             {std::string("language-"), std::string("lang-")}) {
          const auto position = classes.find(prefix);
          if (position != std::string::npos) {
            size_t end = position + prefix.size();
            while (end < classes.size() &&
                   (std::isalnum(static_cast<unsigned char>(classes[end])) ||
                    classes[end] == '_' || classes[end] == '-'))
              ++end;
            language = classes.substr(position + prefix.size(),
                                      end - position - prefix.size());
            break;
          }
        }
        break;
      }
      auto *value = xmlNodeGetContent(current);
      std::string code = value ? reinterpret_cast<const char *>(value) : "";
      if (value)
        xmlFree(value);
      std::replace(code.begin(), code.end(), '\r', '\n');
      while (!code.empty() && code.front() == '\n')
        code.erase(code.begin());
      while (!code.empty() && code.back() == '\n')
        code.pop_back();
      Newline(output);
      output += "```" + language + "\n" + code + "\n```\n";
      continue;
    }
    if (name == "li") {
      Newline(output);
      output += "- ";
      AppendInlineText(current->children, output);
      Newline(output);
      continue;
    }
    const bool block = name == "p" || name == "div" || name == "section" ||
                       name == "article" || name == "li" || name == "tr" ||
                       name == "table" || name == "pre" || name == "blockquote";
    if (block)
      Newline(output);
    if (name.size() == 2 && name[0] == 'h' && name[1] >= '1' &&
        name[1] <= '6') {
      Newline(output);
      output.append(static_cast<size_t>(name[1] - '0'), '#');
      output.push_back(' ');
    } else if (name == "br") {
      Newline(output);
    }
    const auto before = output.size();
    RenderNode(current->children, base_url, output, images);
    const std::string content = output.substr(before);
    if (name == "a") {
      const auto href = Attribute(current, "href");
      bool contains_image = false;
      for (auto *child = current->children; child; child = child->next)
        if (child->type == XML_ELEMENT_NODE &&
            !xmlStrcasecmp(child->name, BAD_CAST "img")) {
          contains_image = true;
          break;
        }
      if (!href.empty() && !content.empty() && !contains_image) {
        output.resize(before);
        output += "[" + content + "](" + AbsUrl(base_url, href) + ")";
      }
    }
    if (name == "strong" || name == "b") {
      output.insert(before, "**");
      output += "**";
    } else if (name == "em" || name == "i") {
      output.insert(before, "*");
      output += "*";
    } else if (name == "code" && name != "pre") {
      output.insert(before, "`");
      output += "`";
    }
    if (block || name == "h1" || name == "h2" || name == "h3" || name == "h4" ||
        name == "h5" || name == "h6") {
      Newline(output);
    }
  }
}

void DownloadImages(WebDocument &document, const fs::path &work_dir,
                    const WebProgressFn &progress) {
  const auto image_dir = work_dir / "web_images";
  fs::create_directories(image_dir);
  if (progress)
    progress("image_download", document.images.empty() ? 100.0 : 0.0, 0,
             static_cast<int>(document.images.size()));
  for (size_t i = 0; i < document.images.size(); ++i) {
    const auto &image = document.images[i];
    CURL *curl = curl_easy_init();
    if (!curl)
      continue;
    const auto path = image_dir / ("image_" + std::to_string(i) +
                                   ExtensionFor(image.url, ""));
    std::FILE *output = std::fopen(path.string().c_str(), "wb");
    if (!output) {
      curl_easy_cleanup(curl);
      continue;
    }
    curl_easy_setopt(curl, CURLOPT_URL, image.url.c_str());
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, AppendFile);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, output);
    const auto code = curl_easy_perform(curl);
    std::fclose(output);
    curl_easy_cleanup(curl);
    if (code == CURLE_OK && fs::file_size(path) > 0) {
      document.images[i].local_path = path;
    } else {
      fs::remove(path);
    }
    if (progress)
      progress("image_download", 100.0 * (i + 1) / document.images.size(),
               static_cast<int>(i + 1),
               static_cast<int>(document.images.size()));
  }
}

} // namespace

bool LooksLikeWebChallenge(const std::string &html) {
  const auto value = Lower(html);
  return value.find("challenge-platform") != std::string::npos ||
         value.find("__jsl_clearance") != std::string::npos ||
         value.find("security verification") != std::string::npos ||
         value.find("please complete the captcha") != std::string::npos ||
         (value.find("<title>403 forbidden") != std::string::npos &&
          value.find("waf") != std::string::npos);
}

std::optional<fs::path> TryDownloadDirectUrl(const std::string &url,
                                             const fs::path &work_dir) {
  const auto downloaded = Download(url);
  if (LooksLikeHtml(downloaded)) {
    WriteCachedHtml(work_dir, downloaded.body);
    return std::nullopt;
  }
  fs::create_directories(work_dir);
  const auto path =
      work_dir / ("direct" + ExtensionFor(url, downloaded.content_type));
  std::ofstream output(path, std::ios::binary);
  output << downloaded.body;
  if (!output)
    throw std::runtime_error("Unable to store downloaded document");
  return path;
}

WebDocument FetchAndConvertWeb(const std::string &url, const fs::path &work_dir,
                               const WebProgressFn &progress) {
  if (progress)
    progress("web_fetch", 0.0, 0, 1);
  auto downloaded_html = ReadCachedHtml(work_dir);
  if (!downloaded_html) {
    const auto downloaded = Download(url);
    downloaded_html = downloaded.body;
    WriteCachedHtml(work_dir, *downloaded_html);
  }
  const bool challenged = LooksLikeWebChallenge(*downloaded_html);
  // Most article sites already include the complete article in their server
  // HTML. Avoid paying a 30-second Chromium startup/network timeout in that
  // common case; use Chromium only for JS-only pages or WAF interstitials.
  std::optional<std::string> rendered;
  if (challenged || !HasUsableServerContent(*downloaded_html, url))
    rendered = ChromiumDom(url, work_dir);
  const auto html = rendered && !LooksLikeWebChallenge(*rendered)
                        ? *rendered
                        : *downloaded_html;
  if (LooksLikeWebChallenge(html))
    throw std::runtime_error("HTTP response contains a web challenge");
  if (progress)
    progress("web_fetch", 100.0, 1, 1);
  if (progress)
    progress("dom_parse", 0.0, 0, 1);
  htmlDocPtr document = htmlReadMemory(
      html.data(), static_cast<int>(html.size()), url.c_str(), "UTF-8",
      HTML_PARSE_RECOVER | HTML_PARSE_NOERROR | HTML_PARSE_NOWARNING |
          HTML_PARSE_NONET);
  if (!document)
    throw std::runtime_error("Unable to parse HTML document");
  WebDocument result;
  auto *root = xmlDocGetRootElement(document);
  if (root) {
    auto *content_root = FindContentRoot(root);
    RenderNode(content_root == root ? root : content_root->children, url,
               result.markdown, result.images);
    const auto title = DocumentTitle(root);
    if (!title.empty())
      result.markdown = "# " + title + "\n\n" + result.markdown;
  }
  xmlFreeDoc(document);
  result.markdown = NormalizeMarkdown(std::move(result.markdown));
  if (progress)
    progress("dom_parse", 100.0, 1, 1);
  DownloadImages(result, work_dir, progress);
  return result;
}

} // namespace file2md
