# FetchFile2MDPdfium.cmake
# Download the platform-tested PDFium runtime to the default user cache.
# This is the normal path; system PDFium and FILE2MD_PDFIUM_LIBRARY are fallbacks/overrides.
set(FILE2MD_PDFIUM_FETCH ON CACHE BOOL
    "Download PDFium to the user cache when no explicit library is set")
set(FILE2MD_PDFIUM_URL
    "https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/libpdfium.so"
    CACHE STRING "File2MD PDFium runtime URL")
set(FILE2MD_PDFIUM_SHA256
    "e175210492697355f95241ca94ebb7fc20d153f48a0aa806f69f5345ab80a069"
    CACHE STRING "SHA-256 of the File2MD PDFium runtime")
set(FILE2MD_THIRDPARTY_DIR
    "$ENV{FILE2MD_THIRDPARTY_DIR}"
    CACHE PATH "Directory containing downloaded File2MD third-party runtimes")
if(NOT FILE2MD_THIRDPARTY_DIR)
    set(FILE2MD_THIRDPARTY_DIR "$ENV{HOME}/.cache/file2md/thirdparty"
        CACHE PATH "Directory containing downloaded File2MD third-party runtimes" FORCE)
endif()
set(FILE2MD_DOWNLOADED_PDFIUM
    "${FILE2MD_THIRDPARTY_DIR}/libpdfium.so")

if(FILE2MD_PDFIUM_FETCH AND NOT FILE2MD_PDFIUM_LIBRARY
   AND NOT EXISTS "${FILE2MD_DOWNLOADED_PDFIUM}")
    file(MAKE_DIRECTORY "${FILE2MD_THIRDPARTY_DIR}")
    message(STATUS "Downloading File2MD PDFium runtime to ${FILE2MD_DOWNLOADED_PDFIUM}")
    file(DOWNLOAD "${FILE2MD_PDFIUM_URL}" "${FILE2MD_DOWNLOADED_PDFIUM}"
         EXPECTED_HASH "SHA256=${FILE2MD_PDFIUM_SHA256}"
         STATUS FILE2MD_PDFIUM_DOWNLOAD_STATUS
         SHOW_PROGRESS)
    list(GET FILE2MD_PDFIUM_DOWNLOAD_STATUS 0 FILE2MD_PDFIUM_DOWNLOAD_CODE)
    if(NOT FILE2MD_PDFIUM_DOWNLOAD_CODE EQUAL 0)
        file(REMOVE "${FILE2MD_DOWNLOADED_PDFIUM}")
        message(WARNING "Could not download PDFium; Poppler fallback will be used: ${FILE2MD_PDFIUM_DOWNLOAD_STATUS}")
    endif()
endif()
if(NOT FILE2MD_PDFIUM_LIBRARY AND EXISTS "${FILE2MD_DOWNLOADED_PDFIUM}")
    set(FILE2MD_PDFIUM_LIBRARY "${FILE2MD_DOWNLOADED_PDFIUM}" CACHE FILEPATH
        "PDFium shared library (libpdfium.so), if available" FORCE)
endif()
