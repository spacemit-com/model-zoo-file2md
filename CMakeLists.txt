cmake_minimum_required(VERSION 3.18)
project(File2MD VERSION 0.1.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Markdown parity relies on implicit FMA contraction, which GCC only emits from
# -O2 upwards; an empty build type (ai-sdk `mm`, test.yaml, plain cmake) would
# build at -O0 and both change the output and fail the exact RISC-V goldens.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()
# Keep -ffp-contract=fast meaningful in Release: GCC honours it only from -O2.

option(FILE2MD_BUILD_EXAMPLES "Build File2MD command-line example" ON)
option(FILE2MD_BUILD_TESTS "Build File2MD contract tests" ON)
option(FILE2MD_ENABLE_WEB_CONVERTER "Enable HTTP/HTTPS web input conversion" ON)
option(BUILD_PYTHON_BINDINGS "Build the spacemit_file2md Python extension" OFF)
# The SpacemiT EP is always selected at run time through
# File2MDProvider::kSpacemiT; there is no compile-time EP switch.
option(FILE2MD_MODEL_FETCH_OFF
       "Disable configure-time File2MD model download" ON)
option(FILE2MD_REQUIRE_PDFIUM
       "Fail configuration when PDFium is unavailable" OFF)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchFile2MDModel.cmake)

set(_file2md_opencv_components core imgproc imgcodecs)
if(NOT OpenCV_DIR AND "$ENV{OpenCV_DIR}" STREQUAL ""
   AND NOT OpenCV_ROOT AND "$ENV{OpenCV_ROOT}" STREQUAL "")
    # Versioned lookup skips OpenCV 4.6 before its targets are imported.
    # OpenCV's config only accepts requests for the same major version.
    find_package(OpenCV 4.7 QUIET CONFIG COMPONENTS ${_file2md_opencv_components})
    if(NOT OpenCV_FOUND)
        find_package(OpenCV 5 QUIET CONFIG COMPONENTS ${_file2md_opencv_components}
            PATHS /opt/opencv-spacemit/lib/cmake/opencv5)
    endif()
    if(NOT OpenCV_FOUND)
        find_package(OpenCV 4.7 QUIET CONFIG COMPONENTS ${_file2md_opencv_components}
            PATHS /opt/opencv-spacemit/lib/cmake/opencv4 NO_DEFAULT_PATH)
    endif()
endif()
if(NOT OpenCV_FOUND)
    find_package(OpenCV QUIET CONFIG COMPONENTS ${_file2md_opencv_components})
endif()
if(NOT OpenCV_FOUND OR OpenCV_VERSION VERSION_LESS 4.7)
    message(FATAL_ERROR
        "File2MD requires OpenCV 4.7 or newer for JPEG 4:4:4 encoding. "
        "Install a compatible libopencv-dev or opencv-spacemit, or set OpenCV_DIR "
        "to a compatible installation. Clear an old OpenCV_DIR cache entry with -UOpenCV_DIR.")
endif()
message(STATUS "Using OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")
# ONNX Runtime selection, in order:
#   1. FILE2MD_ORT_LIBRARY / FILE2MD_ORT_ROOT (explicit, e.g. development builds);
#   2. the validated SpacemiT EP runtime set in ~/.cache/file2md/thirdparty
#      (downloaded by cmake/FetchFile2MDSpacemitEP.cmake or scripts/download_ep.sh);
#   3. the system SpacemiT ONNX Runtime used by ai-sdk packages;
#   4. find_package(onnxruntime).
set(FILE2MD_ORT_ROOT "$ENV{FILE2MD_ORT_ROOT}" CACHE PATH "ONNX Runtime prefix")
set(FILE2MD_ORT_LIBRARY "$ENV{FILE2MD_ORT_LIBRARY}" CACHE FILEPATH "ONNX Runtime shared library")
# Discover into local variables: find_file/find_path skip the search when a
# variable is already defined, and the cache entries above are defined (empty)
# from the first configure on. The cache is updated with the result afterwards
# so repeated configures stay consistent.
set(_file2md_ort_root "${FILE2MD_ORT_ROOT}")
set(_file2md_ort_library "${FILE2MD_ORT_LIBRARY}")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchFile2MDSpacemitEP.cmake)
if(NOT _file2md_ort_library AND NOT _file2md_ort_root AND FILE2MD_SPACEMIT_EP_READY)
    set(_file2md_ort_root "${FILE2MD_SPACEMIT_EP_ROOT}")
endif()
if(NOT _file2md_ort_library AND _file2md_ort_root)
    # find_file caches its result even for local variables; use direct EXISTS
    # checks to stay cache-safe across repeated configures.
    foreach(_ort_name IN ITEMS
            "libonnxruntime.so.1"
            "libonnxruntime.so")
        if(EXISTS "${_file2md_ort_root}/${_ort_name}")
            set(_file2md_ort_library "${_file2md_ort_root}/${_ort_name}")
            break()
        endif()
        if(EXISTS "${_file2md_ort_root}/lib/${_ort_name}")
            set(_file2md_ort_library "${_file2md_ort_root}/lib/${_ort_name}")
            break()
        endif()
    endforeach()
endif()
if(NOT _file2md_ort_library AND EXISTS "/usr/lib/libonnxruntime.so.1.24.2+spacemit.a1")
    set(_file2md_ort_library "/usr/lib/libonnxruntime.so.1.24.2+spacemit.a1")
endif()
if(_file2md_ort_root)
    foreach(_ort_inc_dir IN ITEMS
            "${_file2md_ort_root}/include/onnxruntime"
            "${_file2md_ort_root}/include")
        if(EXISTS "${_ort_inc_dir}/onnxruntime_cxx_api.h")
            set(_file2md_ort_include_dir "${_ort_inc_dir}")
            break()
        endif()
    endforeach()
endif()
if(NOT _file2md_ort_include_dir)
    foreach(_ort_inc_dir IN ITEMS
            "/usr/include/onnxruntime"
            "/usr/include")
        if(EXISTS "${_ort_inc_dir}/onnxruntime_cxx_api.h")
            set(_file2md_ort_include_dir "${_ort_inc_dir}")
            break()
        endif()
    endforeach()
endif()
if(_file2md_ort_include_dir)
    set(FILE2MD_ORT_INCLUDE_DIR "${_file2md_ort_include_dir}" CACHE PATH
        "ONNX Runtime include directory" FORCE)
endif()
if(_file2md_ort_library)
    set(FILE2MD_ORT_LIBRARY "${_file2md_ort_library}" CACHE FILEPATH
        "ONNX Runtime shared library" FORCE)
    if(_file2md_ort_root)
        set(FILE2MD_ORT_ROOT "${_file2md_ort_root}" CACHE PATH "ONNX Runtime prefix" FORCE)
    endif()
endif()
if(FILE2MD_ORT_LIBRARY)
    message(STATUS "Using ONNX Runtime: ${FILE2MD_ORT_LIBRARY}")
    # Installed binaries must still find an ONNX Runtime outside the system
    # library path, e.g. the one in the third-party cache.
    if(NOT DEFINED CMAKE_INSTALL_RPATH_USE_LINK_PATH)
        set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
    endif()
endif()
if(FILE2MD_ORT_LIBRARY)
    add_library(file2md_onnxruntime SHARED IMPORTED)
    set_target_properties(file2md_onnxruntime PROPERTIES
        IMPORTED_LOCATION "${FILE2MD_ORT_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${FILE2MD_ORT_INCLUDE_DIR}")
else()
    find_package(onnxruntime CONFIG REQUIRED)
    add_library(file2md_onnxruntime ALIAS onnxruntime::onnxruntime)
endif()
find_package(PkgConfig REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
pkg_check_modules(POPPLER REQUIRED IMPORTED_TARGET poppler-cpp)
pkg_check_modules(ARCHIVE REQUIRED IMPORTED_TARGET libarchive)
pkg_check_modules(LIBXML2 REQUIRED IMPORTED_TARGET libxml-2.0)
if(FILE2MD_ENABLE_WEB_CONVERTER)
    pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl)
endif()

# PDFium is an optional enhancement. The supported default is the
# File2MD third-party runtime in ~/.cache/file2md/thirdparty.
# FILE2MD_PDFIUM_LIBRARY remains an explicit override for custom installations.
set(FILE2MD_PDFIUM_LIBRARY
    "$ENV{FILE2MD_PDFIUM_LIBRARY}"
    CACHE FILEPATH "Custom PDFium shared library (libpdfium.so), optional")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchFile2MDPdfium.cmake)
if(NOT FILE2MD_PDFIUM_LIBRARY)
    # Compatibility fallback for images that already ship system PDFium.
    # Search in a local variable: the cache entry above is defined (empty)
    # from the first configure on, which would stop find_library searching.
    find_library(_file2md_pdfium_library
        NAMES pdfium libpdfium.so
        PATHS /usr/lib /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}
              /usr/local/lib /lib /lib/${CMAKE_LIBRARY_ARCHITECTURE})
    if(_file2md_pdfium_library)
        set(FILE2MD_PDFIUM_LIBRARY "${_file2md_pdfium_library}" CACHE FILEPATH
            "Custom PDFium shared library (libpdfium.so), optional" FORCE)
    endif()
endif()
if(FILE2MD_PDFIUM_LIBRARY AND NOT EXISTS "${FILE2MD_PDFIUM_LIBRARY}")
    message(FATAL_ERROR "FILE2MD_PDFIUM_LIBRARY does not exist: ${FILE2MD_PDFIUM_LIBRARY}")
endif()
if(FILE2MD_REQUIRE_PDFIUM AND NOT FILE2MD_PDFIUM_LIBRARY)
    message(FATAL_ERROR
        "PDFium is required but was not found. Install libpdfium.so, enable "
        "FILE2MD_PDFIUM_FETCH, or set FILE2MD_PDFIUM_LIBRARY.")
elseif(FILE2MD_PDFIUM_LIBRARY)
    message(STATUS "Using PDFium: ${FILE2MD_PDFIUM_LIBRARY}")
else()
    message(WARNING "PDFium not found; Poppler will be used for PDF rendering.")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedLanguageModel.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedCodeLanguageModel.cmake)
add_library(file2md
    src/file2md_adapter.cpp
    src/file2md_engine.cpp
    src/backends/backend_factory.cpp
    src/backends/pipeline/pipeline_backend.cpp
    src/input/input_resolver.cpp
    src/input/direct_converter.cpp
    src/input/pdf_classifier.cpp
    src/input/pdfium_renderer.cpp
    src/models/layout_model.cpp
    src/models/code_language.cpp
    ${FILE2MD_CODE_LANGUAGE_MODEL_SOURCE}
    src/models/image_preprocess.cpp
    src/models/ocr_model.cpp
    src/models/ocr_geometry.cpp
    src/models/reference_min_area_rect.cpp
    src/models/reference_ocr_warp.cpp
    src/models/ocr_preprocess.cpp
    src/third_party/clipper6/clipper.cpp
    src/models/formula_model.cpp
    src/models/formula_preprocess.cpp
    src/models/formula_latex.cpp
    src/models/table_model.cpp
    src/models/table_structure.cpp
    src/models/flowchart_graph.cpp
    src/models/flowchart_model.cpp
    src/pipeline/document_pipeline.cpp
    src/pipeline/formula_numbers.cpp
    src/pipeline/table_inline.cpp
    src/pipeline/native_text.cpp
    src/pipeline/text_language.cpp
    ${FILE2MD_LANGUAGE_MODEL_SOURCE}
    src/third_party/fasttext/src/args.cc
    src/third_party/fasttext/src/densematrix.cc
    src/third_party/fasttext/src/dictionary.cc
    src/third_party/fasttext/src/fasttext.cc
    src/third_party/fasttext/src/loss.cc
    src/third_party/fasttext/src/matrix.cc
    src/third_party/fasttext/src/model.cc
    src/third_party/fasttext/src/productquantizer.cc
    src/third_party/fasttext/src/quantmatrix.cc
    src/third_party/fasttext/src/vector.cc
    src/pipeline/visual_blocks.cpp
    src/pipeline/document_postprocessor.cpp
    src/pipeline/table_merge.cpp
    src/render/markdown_renderer.cpp
    src/render/table_html.cpp
    src/render/image_writer.cpp
      src/input/image_pdf.cpp
    src/runtime/onnx_runtime.cpp
)
if(FILE2MD_ENABLE_WEB_CONVERTER)
    target_sources(file2md PRIVATE src/input/web_converter.cpp)
endif()
add_library(File2MD::file2md ALIAS file2md)

target_include_directories(file2md
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(file2md
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE
        file2md_onnxruntime
        ${OpenCV_LIBS}
        PkgConfig::POPPLER
        PkgConfig::ARCHIVE
        PkgConfig::LIBXML2
)
if(FILE2MD_ENABLE_WEB_CONVERTER)
    target_link_libraries(file2md PRIVATE PkgConfig::CURL)
    target_compile_definitions(file2md PRIVATE FILE2MD_ENABLE_WEB_CONVERTER=1)
endif()
target_compile_definitions(file2md PRIVATE
    FILE2MD_VERSION="${PROJECT_VERSION}"
    $<$<BOOL:${FILE2MD_PDFIUM_LIBRARY}>:FILE2MD_SYSTEM_PDFIUM_LIBRARY="${FILE2MD_PDFIUM_LIBRARY}">
    FILE2MD_SPACEMIT_EP_NAME="${FILE2MD_SPACEMIT_EP_NAME}"
)
target_compile_options(file2md PRIVATE -Wall -Wextra -Wpedantic)
# The installed OpenCV 5 wheel contracts caliper multiply/add operations on
# RISC-V. Different rounding is amplified by pyclipper's integer truncation.
set_source_files_properties(src/models/reference_min_area_rect.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=fast;-fno-strict-aliasing")
set_source_files_properties(src/models/reference_ocr_warp.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

if(FILE2MD_BUILD_EXAMPLES)
    add_executable(file2md_demo examples/file2md_demo.cpp)
    target_link_libraries(file2md_demo PRIVATE File2MD::file2md)
endif()

if(FILE2MD_BUILD_TESTS)
    enable_testing()
    add_executable(file2md_paragraph_logic_test tests/paragraph_logic_test.cpp)
    target_include_directories(file2md_paragraph_logic_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_paragraph_logic_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_PARAGRAPH_LOGIC_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/paragraph-logic.json")
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_CODE_LANGUAGE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/code-language.json")
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_PARAGRAPH_GROUP_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/paragraph-groups.json")
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_POSTOCR_LOGIC_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/postocr-logic.json")
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_MARGIN_LOGIC_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/margin-logic.json")
    target_compile_definitions(file2md_paragraph_logic_test PRIVATE FILE2MD_RENDERING_LOGIC_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/rendering-logic.json")
    add_test(NAME file2md-paragraph-logic COMMAND file2md_paragraph_logic_test)
    set(FILE2MD_PREPROCESS_FIXTURE_SUFFIX "")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        set(FILE2MD_PREPROCESS_FIXTURE_SUFFIX "-rvv")
    endif()
    add_executable(file2md_contract_test tests/file2md_contract_test.cpp)
    target_link_libraries(file2md_contract_test PRIVATE File2MD::file2md)
    add_test(NAME file2md-contract COMMAND file2md_contract_test)
    add_executable(file2md_postprocessor_test tests/document_postprocessor_test.cpp)
    target_include_directories(file2md_postprocessor_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_postprocessor_test PRIVATE File2MD::file2md)
    add_test(NAME file2md-postprocessor COMMAND file2md_postprocessor_test)
    add_executable(file2md_table_merge_test tests/table_merge_test.cpp)
    target_include_directories(file2md_table_merge_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_table_merge_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_table_merge_test PRIVATE FILE2MD_TABLE_MERGE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/table-merge.json")
    add_test(NAME file2md-table-merge COMMAND file2md_table_merge_test)
    add_executable(file2md_page_finalization_test tests/page_finalization_test.cpp)
    target_include_directories(file2md_page_finalization_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_page_finalization_test PRIVATE File2MD::file2md)
    add_test(NAME file2md-page-finalization COMMAND file2md_page_finalization_test)
    target_compile_definitions(file2md_page_finalization_test PRIVATE FILE2MD_FORMULA_TAG_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/formula-tags.json")
    target_compile_definitions(file2md_page_finalization_test PRIVATE FILE2MD_TABLE_HTML_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/table-html.json")
    target_compile_definitions(file2md_page_finalization_test PRIVATE FILE2MD_FORMULA_SEQUENCE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/formula-sequences.json")
    add_executable(file2md_pdf_classifier_test tests/pdf_classifier_test.cpp)
    target_include_directories(file2md_pdf_classifier_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_pdf_classifier_test PRIVATE File2MD::file2md)
    add_test(NAME file2md-pdf-classifier COMMAND file2md_pdf_classifier_test)
    add_executable(file2md_ocr_geometry_test tests/ocr_geometry_test.cpp)
    target_include_directories(file2md_ocr_geometry_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_ocr_geometry_test PRIVATE File2MD::file2md)
    add_test(NAME file2md-ocr-geometry COMMAND file2md_ocr_geometry_test)
    add_executable(file2md_ocr_span_test tests/ocr_span_test.cpp)
    target_include_directories(file2md_ocr_span_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_ocr_span_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_ocr_span_test PRIVATE FILE2MD_OCR_SPAN_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ocr-spans.json")
    target_compile_definitions(file2md_ocr_span_test PRIVATE FILE2MD_OCR_QUAD_ORDER_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ocr-quad-order.json")
    target_compile_definitions(file2md_ocr_span_test PRIVATE FILE2MD_ROTATED_RECT_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/rotated-rects.json")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
        target_compile_definitions(file2md_ocr_span_test PRIVATE FILE2MD_MINRECT_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/min-area-rect-rvv.json")
        target_compile_definitions(file2md_ocr_span_test PRIVATE FILE2MD_BOXPOINTS_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/box-points-rvv.json")
    endif()
    add_test(NAME file2md-ocr-spans COMMAND file2md_ocr_span_test)
    add_executable(file2md_ocr_preprocess_test tests/ocr_preprocess_test.cpp)
    target_include_directories(file2md_ocr_preprocess_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_ocr_preprocess_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_ocr_preprocess_test PRIVATE FILE2MD_OCR_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ocr-preprocess${FILE2MD_PREPROCESS_FIXTURE_SUFFIX}.json")
    target_compile_definitions(file2md_ocr_preprocess_test PRIVATE FILE2MD_OCR_CROP_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ocr-crops.json")
    add_test(NAME file2md-ocr-preprocess COMMAND file2md_ocr_preprocess_test)
    add_executable(file2md_native_text_test tests/native_text_test.cpp)
    target_include_directories(file2md_native_text_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_native_text_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_native_text_test PRIVATE FILE2MD_NATIVE_TEXT_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/native-text.json")
    target_compile_definitions(file2md_native_text_test PRIVATE FILE2MD_LANGUAGE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/text-language.json")
    add_test(NAME file2md-native-text COMMAND file2md_native_text_test)
    add_executable(file2md_formula_preprocess_test tests/formula_preprocess_test.cpp)
    target_include_directories(file2md_formula_preprocess_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_formula_preprocess_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_formula_preprocess_test PRIVATE FILE2MD_FORMULA_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/formula-preprocess${FILE2MD_PREPROCESS_FIXTURE_SUFFIX}.json")
    add_test(NAME file2md-formula-preprocess COMMAND file2md_formula_preprocess_test)
    add_executable(file2md_reference_postprocess_test tests/reference_postprocess_test.cpp)
    target_include_directories(file2md_reference_postprocess_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_reference_postprocess_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_reference_postprocess_test PRIVATE FILE2MD_POSTPROCESS_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/postprocess.json")
    add_test(NAME file2md-reference-postprocess COMMAND file2md_reference_postprocess_test)
    add_executable(file2md_table_inline_test tests/table_inline_test.cpp)
    target_include_directories(file2md_table_inline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(file2md_table_inline_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_table_inline_test PRIVATE FILE2MD_TABLE_INLINE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/table-inline.json")
    add_test(NAME file2md-table-inline COMMAND file2md_table_inline_test)
    add_executable(file2md_image_preprocess_test tests/image_preprocess_test.cpp)
    target_include_directories(file2md_image_preprocess_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_image_preprocess_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_image_preprocess_test PRIVATE FILE2MD_RVV_RESIZE_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/resize-rvv.json")
    target_compile_definitions(file2md_image_preprocess_test PRIVATE FILE2MD_IMAGE_PDF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/image-pdf.json")
    add_test(NAME file2md-image-preprocess COMMAND file2md_image_preprocess_test)
    add_executable(file2md_flowchart_graph_test tests/flowchart_graph_test.cpp)
    target_include_directories(file2md_flowchart_graph_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(file2md_flowchart_graph_test PRIVATE File2MD::file2md)
    target_compile_definitions(file2md_flowchart_graph_test PRIVATE FILE2MD_FLOWCHART_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flowchart-logic.json")
    add_test(NAME file2md-flowchart-graph COMMAND file2md_flowchart_graph_test)
    if(FILE2MD_ENABLE_WEB_CONVERTER)
        add_executable(file2md_web_converter_test tests/web_converter_test.cpp)
        target_include_directories(file2md_web_converter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(file2md_web_converter_test PRIVATE File2MD::file2md)
        add_test(NAME file2md-web-converter COMMAND file2md_web_converter_test)
    endif()
endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_spacemit_file2md python/file2md_bindings.cpp)
    target_link_libraries(_spacemit_file2md PRIVATE File2MD::file2md)
    target_include_directories(_spacemit_file2md PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(_spacemit_file2md PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/spacemit_file2md"
    )
endif()

include(GNUInstallDirs)
install(TARGETS file2md
    EXPORT File2MDTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/file2md_service.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(TARGET file2md_demo)
    install(TARGETS file2md_demo RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(TARGET _spacemit_file2md)
    install(TARGETS _spacemit_file2md LIBRARY DESTINATION .)
endif()
install(DIRECTORY configs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/file2md)
install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md)
install(FILES docs/licenses/mineru-LICENSE.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/mineru)
install(FILES src/third_party/magika/LICENSE src/third_party/magika/README.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/magika)
install(FILES src/third_party/fasttext/LICENSE src/third_party/fasttext/README.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/fasttext)
install(FILES src/third_party/clipper6/LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/clipper6)
install(FILES src/third_party/numpy/LICENSE.txt
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/numpy)
install(FILES src/third_party/opencv5/LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/file2md/opencv5)
