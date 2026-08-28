# FetchFile2MDModel.cmake - optionally fetch File2MD ONNX models to cache.
# Sets: FILE2MD_MODEL_DIR
#
# By default the SDK does not download models during CMake configure. Set
# FILE2MD_MODEL_FETCH_OFF=OFF to enable configure-time download, matching the
# ASR component's model-fetch behavior. Runtime users can alternatively run
# scripts/download_models.sh.

if(DEFINED _FETCH_FILE2MD_MODEL_LOADED)
  return()
endif()
set(_FETCH_FILE2MD_MODEL_LOADED ON)

set(_FILE2MD_MODEL_URL
    "https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/PDF-Extract-Kit-onnx.tar.gz")
set(_FILE2MD_MODEL_NAME "k3-int8")
set(_FILE2MD_MODEL_REQUIRED_FILES
    "Layout/layout_onnx/detector.dynq.onnx"
    "OCR/paddleocr_onnx/ch_PP-OCRv6_small_det_infer.dynq.onnx"
    "MFR/mfr_onnx/unimernet_hf_small_2503/encoder.dynq.onnx"
    "TabRec/RtdetrTable/rtdetr_l_wired.dynq.onnx"
    "flowchart/node_det/fc_20250513_22classes.dynq.onnx")

if(DEFINED ENV{FILE2MD_MODEL_DIR} AND NOT "$ENV{FILE2MD_MODEL_DIR}" STREQUAL "")
  set(_FILE2MD_CACHE_ROOT "$ENV{FILE2MD_MODEL_DIR}")
elseif(DEFINED ENV{HOME})
  set(_FILE2MD_CACHE_ROOT "$ENV{HOME}/.cache/models/file2md")
else()
  set(_FILE2MD_CACHE_ROOT "${CMAKE_BINARY_DIR}/.cache/models/file2md")
endif()
set(_FILE2MD_MODEL_DIR "${_FILE2MD_CACHE_ROOT}")

set(_file2md_need_download OFF)
foreach(_file IN LISTS _FILE2MD_MODEL_REQUIRED_FILES)
  if(NOT EXISTS "${_FILE2MD_MODEL_DIR}/${_file}")
    set(_file2md_need_download ON)
    break()
  endif()
endforeach()

if(_file2md_need_download)
  if(DEFINED FILE2MD_MODEL_FETCH_OFF AND FILE2MD_MODEL_FETCH_OFF)
    message(WARNING
      "File2MD models not found at ${_FILE2MD_MODEL_DIR}; configure-time "
      "fetch disabled (FILE2MD_MODEL_FETCH_OFF). Run scripts/download_models.sh "
      "or configure with -DFILE2MD_MODEL_FETCH_OFF=OFF.")
  else()
    message(STATUS "Fetching File2MD models to ${_FILE2MD_MODEL_DIR} ...")
    file(MAKE_DIRECTORY "${_FILE2MD_MODEL_DIR}")
    set(_file2md_temp "${_FILE2MD_MODEL_DIR}.extract")
    file(REMOVE_RECURSE "${_file2md_temp}")
    file(MAKE_DIRECTORY "${_file2md_temp}")
    set(_file2md_archive "${_FILE2MD_MODEL_DIR}/PDF-Extract-Kit-onnx.tar.gz")
    file(DOWNLOAD
      "${_FILE2MD_MODEL_URL}" "${_file2md_archive}"
      SHOW_PROGRESS STATUS _file2md_download_status TLS_VERIFY OFF)
    list(GET _file2md_download_status 0 _file2md_download_code)
    if(NOT _file2md_download_code EQUAL 0)
      list(GET _file2md_download_status 1 _file2md_download_error)
      message(FATAL_ERROR "Failed to download File2MD models: ${_file2md_download_error}")
    endif()
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E tar xzf "${_file2md_archive}"
      WORKING_DIRECTORY "${_file2md_temp}"
      RESULT_VARIABLE _file2md_extract_result)
    if(NOT _file2md_extract_result EQUAL 0)
      message(FATAL_ERROR "Failed to extract File2MD models")
    endif()
    file(GLOB_RECURSE _file2md_markers
      "${_file2md_temp}/Layout/layout_onnx/detector.dynq.onnx")
    list(LENGTH _file2md_markers _file2md_marker_count)
    if(_file2md_marker_count EQUAL 0)
      file(REMOVE_RECURSE "${_file2md_temp}")
      file(REMOVE "${_file2md_archive}")
      message(FATAL_ERROR "File2MD model archive has an unexpected layout")
    endif()
    list(GET _file2md_markers 0 _file2md_marker)
    get_filename_component(_file2md_layout_dir "${_file2md_marker}" DIRECTORY)
    get_filename_component(_file2md_onnx_dir "${_file2md_layout_dir}" DIRECTORY)
    get_filename_component(_file2md_layout_root "${_file2md_onnx_dir}" DIRECTORY)
    file(COPY "${_file2md_layout_root}/" DESTINATION "${_FILE2MD_MODEL_DIR}")
    file(REMOVE_RECURSE "${_file2md_temp}")
    file(REMOVE "${_file2md_archive}")
    foreach(_file IN LISTS _FILE2MD_MODEL_REQUIRED_FILES)
      if(NOT EXISTS "${_FILE2MD_MODEL_DIR}/${_file}")
        message(FATAL_ERROR "File2MD model file missing after extraction: ${_file}")
      endif()
    endforeach()
    message(STATUS "File2MD models ready at ${_FILE2MD_MODEL_DIR}")
  endif()
else()
  message(STATUS "File2MD models found at ${_FILE2MD_MODEL_DIR}")
endif()

set(FILE2MD_MODEL_DIR "${_FILE2MD_MODEL_DIR}" CACHE PATH
    "File2MD model directory" FORCE)
