#include "input/direct_converter.hpp"

#include <algorithm>
#include <archive.h>
#include <archive_entry.h>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <libxml/parser.h>
#include <libxml/tree.h>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace file2md {
namespace fs = std::filesystem;

namespace {
std::string ReadArchive(const fs::path &path, const std::string &wanted) {
  archive *a = archive_read_new();
  archive_read_support_format_zip(a);
  archive_read_support_filter_all(a);
  if (archive_read_open_filename(a, path.c_str(), 10240) != ARCHIVE_OK) {
    std::string e = archive_error_string(a);
    archive_read_free(a);
    throw std::runtime_error(e);
  }
  std::string data;
  archive_entry *entry = nullptr;
  while (archive_read_next_header(a, &entry) == ARCHIVE_OK) {
    if (wanted == archive_entry_pathname(entry)) {
      char buf[8192];
      la_ssize_t n;
      while ((n = archive_read_data(a, buf, sizeof(buf))) > 0)
        data.append(buf, n);
      break;
    }
    archive_read_data_skip(a);
  }
  archive_read_free(a);
  return data;
}

std::vector<std::string> SharedStrings(const fs::path &path) {
  auto xml = ReadArchive(path, "xl/sharedStrings.xml");
  std::vector<std::string> out;
  if (xml.empty())
    return out;
  xmlDocPtr doc = xmlReadMemory(
      xml.data(), xml.size(), "sharedStrings.xml", nullptr,
      XML_PARSE_RECOVER | XML_PARSE_NOERROR | XML_PARSE_NOWARNING);
  if (!doc)
    return out;
  std::function<void(xmlNodePtr, std::string &)> text = [&](xmlNodePtr n,
                                                            std::string &s) {
    for (; n; n = n->next) {
      if (n->type == XML_TEXT_NODE && n->content)
        s += (char *)n->content;
      text(n->children, s);
    }
  };
  std::function<void(xmlNodePtr)> walk = [&](xmlNodePtr n) {
    for (; n; n = n->next) {
      if (n->type == XML_ELEMENT_NODE && !xmlStrcmp(n->name, BAD_CAST "si")) {
        std::string s;
        text(n->children, s);
        out.push_back(s);
      } else
        walk(n->children);
    }
  };
  walk(xmlDocGetRootElement(doc));
  xmlFreeDoc(doc);
  return out;
}
int ColumnIndex(const std::string &ref) {
  int v = 0;
  for (char c : ref) {
    if (!std::isalpha((unsigned char)c))
      break;
    v = v * 26 + (std::toupper(c) - 'A' + 1);
  }
  return std::max(0, v - 1);
}
std::string EscapeCell(std::string value) {
  std::string out;
  for (char c : value) {
    if (c == '\r' || c == '\n') {
      if (out.empty() || out.back() != ' ')
        out.push_back(' ');
    } else if (c == '|')
      out += "\\|";
    else
      out.push_back(c);
  }
  return out;
}
std::string XmlProp(xmlNodePtr node, const char *name) {
  xmlChar *value = xmlGetProp(node, BAD_CAST name);
  if (!value)
    return {};
  std::string result = (char *)value;
  xmlFree(value);
  return result;
}
std::string XmlText(xmlNodePtr node) {
  xmlChar *value = xmlNodeGetContent(node);
  if (!value)
    return {};
  std::string result = (char *)value;
  xmlFree(value);
  return result;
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
} // namespace

std::string ConvertTextDirect(const fs::path &path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream s;
  s << f.rdbuf();
  auto value = s.str();
  std::string normalized;
  for (size_t i = 0; i < value.size(); ++i) {
    if (value[i] == '\r') {
      normalized.push_back('\n');
      if (i + 1 < value.size() && value[i + 1] == '\n')
        ++i;
    } else
      normalized.push_back(value[i]);
  }
  std::string out;
  int newlines = 0;
  for (char c : normalized) {
    if (c == '\n') {
      if (++newlines <= 2)
        out.push_back(c);
    } else {
      newlines = 0;
      out.push_back(c);
    }
  }
  return out;
}

std::string ConvertXlsDirect(const fs::path &path) {
  const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto output =
      fs::temp_directory_path() / ("file2md_xls_" + std::to_string(id) + ".md");
  const auto errors = fs::temp_directory_path() /
                      ("file2md_xls_" + std::to_string(id) + ".log");
  static const std::string script = R"PY(
import sys
import xlrd

def cell_str(value):
    if value is None:
        return ""
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value).replace("\n", " ").replace("|", "\\|")

def grid_to_markdown(grid):
    if not grid:
        return ""
    width = max(len(row) for row in grid)
    rows = [row + [""] * (width - len(row)) for row in grid]
    rows = [row for row in rows if any(value.strip() for value in row)]
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |",
             "| " + " | ".join("---" for _ in rows[0]) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(lines)

book = xlrd.open_workbook(sys.argv[1])
parts = []
for index in range(book.nsheets):
    sheet = book.sheet_by_index(index)
    if sheet.nrows == 0:
        continue
    merged = {}
    for rlo, rhi, clo, chi in sheet.merged_cells:
        top = cell_str(sheet.cell_value(rlo, clo))
        for row in range(rlo, rhi):
            for column in range(clo, chi):
                merged[(row, column)] = ""
        merged[(rlo, clo)] = top
    grid = []
    for row in range(sheet.nrows):
        grid.append([merged.get((row, column), cell_str(sheet.cell_value(row, column)))
                     for column in range(sheet.ncols)])
    while grid and grid[0] and all(row[-1] == "" for row in grid):
        grid = [row[:-1] for row in grid]
    markdown = grid_to_markdown(grid)
    if markdown:
        parts.append(("## " + sheet.name + "\n\n" if book.nsheets > 1 else "") + markdown)
with open(sys.argv[2], "w", encoding="utf-8") as stream:
    stream.write("\n\n".join(parts))
)PY";
  const char *configured = std::getenv("FILE2MD_PYTHON_EXECUTABLE");
  const std::string python = configured && *configured ? configured : "python3";
  const std::string command = ShellQuote(python) + " -c " + ShellQuote(script) +
                              " " + ShellQuote(path.string()) + " " +
                              ShellQuote(output.string()) + " 2>" +
                              ShellQuote(errors.string());
  const int status = std::system(command.c_str());
  if (status != 0 || !fs::is_regular_file(output)) {
    std::ifstream error_stream(errors);
    std::string detail((std::istreambuf_iterator<char>(error_stream)), {});
    fs::remove(output);
    fs::remove(errors);
    throw std::runtime_error("Direct XLS parsing requires xlrd>=2.0.1: " +
                             detail);
  }
  std::ifstream stream(output, std::ios::binary);
  std::string result((std::istreambuf_iterator<char>(stream)), {});
  stream.close();
  fs::remove(output);
  fs::remove(errors);
  return result;
}

std::string ConvertXlsxDirect(const fs::path &path) {
  auto shared = SharedStrings(path);
  auto workbook = ReadArchive(path, "xl/workbook.xml");
  std::vector<std::string> sheet_names;
  if (!workbook.empty()) {
    xmlDocPtr doc = xmlReadMemory(
        workbook.data(), workbook.size(), "workbook.xml", nullptr,
        XML_PARSE_RECOVER | XML_PARSE_NOERROR | XML_PARSE_NOWARNING);
    std::function<void(xmlNodePtr)> walk = [&](xmlNodePtr n) {
      for (; n; n = n->next) {
        if (n->type == XML_ELEMENT_NODE &&
            !xmlStrcmp(n->name, BAD_CAST "sheet"))
          sheet_names.push_back(XmlProp(n, "name"));
        walk(n->children);
      }
    };
    if (doc) {
      walk(xmlDocGetRootElement(doc));
      xmlFreeDoc(doc);
    }
  }
  std::vector<std::string> parts;
  for (int sheet = 1;; ++sheet) {
    auto xml = ReadArchive(path, "xl/worksheets/sheet" + std::to_string(sheet) +
                                     ".xml");
    if (xml.empty())
      break;
    std::map<int, std::map<int, std::string>> cells;
    int maxcol = -1;
    xmlDocPtr doc = xmlReadMemory(xml.data(), xml.size(), "sheet.xml", nullptr,
                                  XML_PARSE_RECOVER | XML_PARSE_NOERROR |
                                      XML_PARSE_NOWARNING);
    std::function<void(xmlNodePtr)> walk = [&](xmlNodePtr n) {
      for (; n; n = n->next) {
        if (n->type == XML_ELEMENT_NODE && !xmlStrcmp(n->name, BAD_CAST "c")) {
          std::string ref = XmlProp(n, "r"), type = XmlProp(n, "t"), value;
          for (xmlNodePtr child = n->children; child; child = child->next) {
            if (child->type != XML_ELEMENT_NODE)
              continue;
            if (!xmlStrcmp(child->name, BAD_CAST "v"))
              value = XmlText(child);
            else if (!xmlStrcmp(child->name, BAD_CAST "is"))
              value = XmlText(child);
          }
          auto digit = ref.find_first_of("0123456789");
          if (digit != std::string::npos) {
            int col = ColumnIndex(ref), row = std::stoi(ref.substr(digit)) - 1;
            if (type == "s" && !value.empty()) {
              size_t id = std::stoul(value);
              value = id < shared.size() ? shared[id] : "";
            }
            cells[row][col] = EscapeCell(value);
            maxcol = std::max(maxcol, col);
          }
        } else
          walk(n->children);
      }
    };
    if (doc) {
      walk(xmlDocGetRootElement(doc));
      xmlFreeDoc(doc);
    }
    if (cells.empty())
      continue;
    std::ostringstream md;
    int lastrow = cells.rbegin()->first;
    for (int row = 0; row <= lastrow; ++row) {
      md << "| ";
      for (int col = 0; col <= maxcol; ++col) {
        md << cells[row][col] << " | ";
      }
      md << "\n";
      if (row == 0) {
        md << "| ";
        for (int col = 0; col <= maxcol; ++col)
          md << "--- | ";
        md << "\n";
      }
    }
    std::string content = md.str();
    if (sheet_names.size() > 1 && sheet - 1 < (int)sheet_names.size())
      content = "## " + sheet_names[sheet - 1] + "\n\n" + content;
    parts.push_back(content);
  }
  std::ostringstream out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i)
      out << "\n\n";
    out << parts[i];
  }
  return out.str();
}
} // namespace file2md
