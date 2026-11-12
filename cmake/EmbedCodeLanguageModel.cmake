# The reference Magika model is small enough to ship with the native library.
# This also keeps wheel inference independent of Python resource paths.
set(_code_model_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/magika")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_code_model_dir}/model.onnx" "${_code_model_dir}/config.min.json")
file(SHA256 "${_code_model_dir}/model.onnx" _code_model_sha)
if(NOT _code_model_sha STREQUAL "924a8841fd3b9b94a115a6a844d70a4d2db94587bbf73007f57eed8fd3ab916a")
    message(FATAL_ERROR "The reference Magika standard_v3_3 model has changed")
endif()
file(READ "${_code_model_dir}/model.onnx" _code_model_hex HEX)
string(REGEX REPLACE "(..)" "0x\\1," _code_model_bytes "${_code_model_hex}")
file(READ "${_code_model_dir}/config.min.json" _code_model_config)
set(FILE2MD_CODE_LANGUAGE_MODEL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/code_language_model_data.cpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${FILE2MD_CODE_LANGUAGE_MODEL_SOURCE}.tmp"
    "#include <cstddef>\nnamespace file2md {\nalignas(64) extern const unsigned char CodeLanguageModelData[] = {${_code_model_bytes}};\nextern const std::size_t CodeLanguageModelSize = sizeof(CodeLanguageModelData);\nextern const char CodeLanguageModelConfig[] = R\"magika(${_code_model_config})magika\";\n}\n")
configure_file("${FILE2MD_CODE_LANGUAGE_MODEL_SOURCE}.tmp" "${FILE2MD_CODE_LANGUAGE_MODEL_SOURCE}" COPYONLY)
file(REMOVE "${FILE2MD_CODE_LANGUAGE_MODEL_SOURCE}.tmp")
