#pragma once

#include <filesystem>
#include <string>

namespace file2md {

struct PdfClassification {
    bool use_text = false;
    std::string reason;
};

PdfClassification ClassifyPdf(const std::filesystem::path& path,int start_page=0,int end_page=-1);

}
