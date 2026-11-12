#include "input/pdf_classifier.hpp"
#include "pipeline/document_pipeline.hpp"

// Keep these behavioral checks active in the Release build used on the board.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {

std::string PdfEscape(const std::string& value){std::string out;for(char ch:value){if(ch=='('||ch==')'||ch=='\\')out.push_back('\\');out.push_back(ch);}return out;}

void WritePdf(const std::filesystem::path& path,const std::string& text){const std::string content="BT /F1 11 Tf 50 740 Td ("+PdfEscape(text)+") Tj ET";std::vector<std::string>objects={"<< /Type /Catalog /Pages 2 0 R >>","<< /Type /Pages /Kids [3 0 R] /Count 1 >>","<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>","<< /Length "+std::to_string(content.size())+" >>\nstream\n"+content+"\nendstream","<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"};std::ostringstream pdf;pdf<<"%PDF-1.4\n";std::vector<size_t>offsets{0};for(size_t i=0;i<objects.size();++i){offsets.push_back(static_cast<size_t>(pdf.tellp()));pdf<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";}const size_t xref=static_cast<size_t>(pdf.tellp());pdf<<"xref\n0 "<<objects.size()+1<<"\n0000000000 65535 f \n";for(size_t i=1;i<offsets.size();++i)pdf<<std::setw(10)<<std::setfill('0')<<offsets[i]<<" 00000 n \n";pdf<<"trailer\n<< /Size "<<objects.size()+1<<" /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";std::ofstream output(path,std::ios::binary);output<<pdf.str();}

}

int main(){namespace fs=std::filesystem;const auto root=fs::temp_directory_path()/"file2md-pdf-classifier";fs::create_directories(root);const auto text_pdf=root/"text.pdf",sparse_pdf=root/"sparse.pdf",punct_pdf=root/"punct.pdf";WritePdf(text_pdf,"This native PDF text layer contains enough readable words for reliable direct extraction and preserves the document content.");WritePdf(sparse_pdf,"short");WritePdf(punct_pdf,std::string(80,'!')+std::string(80,'?')+" readable filler text");const auto text=file2md::ClassifyPdf(text_pdf),sparse=file2md::ClassifyPdf(sparse_pdf),punct=file2md::ClassifyPdf(punct_pdf);assert(text.use_text);assert(!sparse.use_text&&sparse.reason=="insufficient-text");assert(!punct.use_text&&punct.reason=="suspicious-ascii-punctuation");const auto lines=file2md::ExtractPdfTextLines(text_pdf,144,0,0);assert(lines.size()==1&&!lines[0].empty());assert(lines[0][0].text.find("native PDF text layer")!=std::string::npos);assert(lines[0][0].bbox.x1>=90);fs::remove_all(root);std::cout<<"File2MD PDF classifier OK\n";}
