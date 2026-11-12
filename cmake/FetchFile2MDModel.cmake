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

set(_FILE2MD_MODEL_URL "https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/PDF-Extract-Kit-onnx-1.tar.gz")
if(DEFINED ENV{FILE2MD_MODEL_URL} AND NOT "$ENV{FILE2MD_MODEL_URL}" STREQUAL "")
  set(_FILE2MD_MODEL_URL "$ENV{FILE2MD_MODEL_URL}")
endif()
set(_FILE2MD_MODEL_NAME "k3-int8")
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/File2MDModelFiles.txt" _FILE2MD_MODEL_REQUIRED_FILES REGEX "^[^#]")

if(DEFINED ENV{FILE2MD_MODEL_DIR} AND NOT "$ENV{FILE2MD_MODEL_DIR}" STREQUAL "")
  set(_FILE2MD_CACHE_ROOT "$ENV{FILE2MD_MODEL_DIR}")
elseif(DEFINED ENV{HOME})
  set(_FILE2MD_CACHE_ROOT "$ENV{HOME}/.cache/models/file2md")
else()
  set(_FILE2MD_CACHE_ROOT "${CMAKE_BINARY_DIR}/.cache/models/file2md")
endif()
set(_FILE2MD_MODEL_DIR "${_FILE2MD_CACHE_ROOT}")
# The public archive ships the adaptive formula bundle as
# MFR/mfr_onnx/unimernet_hf_small_2503_adaptive and no longer carries the
# legacy unimernet_hf_small_2503 directory. Prefer whichever is present so an
# existing legacy cache keeps working.
set(_FILE2MD_MFR_ADAPTIVE "${_FILE2MD_MODEL_DIR}/MFR/mfr_onnx/unimernet_hf_small_2503_adaptive")
if(EXISTS "${_FILE2MD_MFR_ADAPTIVE}/encoder.dynq.onnx" OR EXISTS "${_FILE2MD_MFR_ADAPTIVE}/encoder.onnx")
  set(_FILE2MD_MFR_DIR "${_FILE2MD_MFR_ADAPTIVE}")
else()
  set(_FILE2MD_MFR_DIR "${_FILE2MD_MODEL_DIR}/MFR/mfr_onnx/unimernet_hf_small_2503")
endif()
set(_FILE2MD_MFR_SCHEDULING_EP OFF)
if("$ENV{MINERU_MFR_SCHEDULING}" STREQUAL "ep" OR "$ENV{MINERU_MFR_SCHEDULING}" STREQUAL "adaptive")
  set(_FILE2MD_MFR_SCHEDULING_EP ON)
  if("$ENV{MINERU_MFR_MODEL_DIR}" STREQUAL "")
    if(DEFINED FILE2MD_MODEL_FETCH_OFF AND FILE2MD_MODEL_FETCH_OFF)
      # Runtime-only setting: the CLI/Python entry point reads this env var,
      # configure-time fetching is disabled, so this is not a configure error.
      message(STATUS "MINERU_MFR_SCHEDULING=$ENV{MINERU_MFR_SCHEDULING}: "
                     "no MINERU_MFR_MODEL_DIR, using the default MFR bundle path")
    else()
      message(FATAL_ERROR "MINERU_MFR_MODEL_DIR must identify the verified MFR bundle")
    endif()
  else()
    set(_FILE2MD_MFR_DIR "$ENV{MINERU_MFR_MODEL_DIR}")
  endif()
endif()

function(_file2md_missing_artifacts output)
  set(_missing "")
  foreach(_group IN LISTS _FILE2MD_MODEL_REQUIRED_FILES)
    string(REPLACE "|" ";" _alternatives "${_group}")
    set(_ready OFF)
    foreach(_candidate IN LISTS _alternatives)
      if(_candidate MATCHES "^@MFR@/")
        string(REPLACE "@MFR@" "${_FILE2MD_MFR_DIR}" _path "${_candidate}")
      else()
        set(_path "${_FILE2MD_MODEL_DIR}/${_candidate}")
      endif()
      if(EXISTS "${_path}" AND NOT IS_DIRECTORY "${_path}")
        file(SIZE "${_path}" _size)
        if(_size GREATER 0)
          set(_ready ON)
          break()
        endif()
      endif()
    endforeach()
    if(NOT _ready)
      list(APPEND _missing "${_group}")
    endif()
  endforeach()
  set(${output} "${_missing}" PARENT_SCOPE)
endfunction()

_file2md_missing_artifacts(_file2md_missing)

if(_file2md_missing)
  if(DEFINED FILE2MD_MODEL_FETCH_OFF AND FILE2MD_MODEL_FETCH_OFF)
    message(WARNING
      "File2MD models not found at ${_FILE2MD_MODEL_DIR}; configure-time "
      "fetch disabled (FILE2MD_MODEL_FETCH_OFF). Run scripts/download_models.sh "
      "or configure with -DFILE2MD_MODEL_FETCH_OFF=OFF.")
  else()
    if("$ENV{MINERU_MFR_SCHEDULING}" STREQUAL "ep" OR "$ENV{MINERU_MFR_SCHEDULING}" STREQUAL "adaptive")
      foreach(_group IN LISTS _file2md_missing)
        if(_group MATCHES "^@MFR@/")
          message(FATAL_ERROR "Selected MFR bundle is incomplete: ${_FILE2MD_MFR_DIR} (${_group})")
        endif()
      endforeach()
    endif()
    message(STATUS "Fetching File2MD models to ${_FILE2MD_MODEL_DIR} ...")
    file(MAKE_DIRECTORY "${_FILE2MD_MODEL_DIR}")
    set(_file2md_temp "${_FILE2MD_MODEL_DIR}.extract")
    file(REMOVE_RECURSE "${_file2md_temp}")
    file(MAKE_DIRECTORY "${_file2md_temp}")
    set(_file2md_archive "${_FILE2MD_MODEL_DIR}/PDF-Extract-Kit-onnx-1.tar.gz")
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
    file(GLOB_RECURSE _file2md_markers "${_file2md_temp}/detector*.onnx")
    list(FILTER _file2md_markers INCLUDE REGEX "/Layout/layout_onnx/detector(\\.dynq)?\\.onnx$")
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
    _file2md_missing_artifacts(_file2md_missing)
    if(_file2md_missing)
      message(FATAL_ERROR "File2MD model artifacts missing after extraction: ${_file2md_missing}")
    endif()
    message(STATUS "File2MD models ready at ${_FILE2MD_MODEL_DIR}")
  endif()
else()
  message(STATUS "File2MD models found at ${_FILE2MD_MODEL_DIR}")
endif()

set(FILE2MD_MODEL_DIR "${_FILE2MD_MODEL_DIR}" CACHE PATH
    "File2MD model directory" FORCE)
