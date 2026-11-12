# Keep the small reference language identifier available in C++ and wheels
# without depending on a Python package or a runtime resource search path.
set(_language_model "${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/fasttext/lid.176.ftz")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_language_model}")
file(SHA256 "${_language_model}" _language_sha256)
if(NOT _language_sha256 STREQUAL "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83")
    message(FATAL_ERROR "The reference fastText language model has changed")
endif()
file(READ "${_language_model}" _language_hex HEX)
string(REGEX REPLACE "(..)" "0x\\1," _language_bytes "${_language_hex}")
set(FILE2MD_LANGUAGE_MODEL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/language_model_data.cpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${FILE2MD_LANGUAGE_MODEL_SOURCE}.tmp"
    "#include <cstddef>\nnamespace file2md {\nextern const unsigned char LanguageModelData[] = {${_language_bytes}};\nextern const std::size_t LanguageModelSize = sizeof(LanguageModelData);\n}\n")
configure_file("${FILE2MD_LANGUAGE_MODEL_SOURCE}.tmp" "${FILE2MD_LANGUAGE_MODEL_SOURCE}" COPYONLY)
file(REMOVE "${FILE2MD_LANGUAGE_MODEL_SOURCE}.tmp")
