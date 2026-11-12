# FetchFile2MDSpacemitEP.cmake
# Download the validated SpacemiT EP runtime set to the user cache:
#   lib/libspacemit_ep.so.2   SpacemiT EP (RPATH $ORIGIN)
#   lib/libspert.so.1         SpeRT, required by the EP
#   lib/libonnxruntime.so.1   the ONNX Runtime build the EP was validated with
#   include/onnxruntime/      matching ONNX Runtime headers
# The EP resolves ONNX Runtime internals from the process, so EP and runtime
# must come from the same set. When no ONNX Runtime is selected explicitly
# (FILE2MD_ORT_ROOT / FILE2MD_ORT_LIBRARY), File2MD builds against the runtime
# in this set, and at run time loads the EP that sits next to that runtime.
# TCM is provided by the system package spacemit-tcm and is not bundled.
#
# Sets: FILE2MD_SPACEMIT_EP_ROOT, FILE2MD_SPACEMIT_EP_READY
set(_file2md_ep_fetch_default OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(_file2md_ep_fetch_default ON)
endif()
option(FILE2MD_SPACEMIT_EP_FETCH
       "Download the validated SpacemiT EP runtime to the user cache"
       ${_file2md_ep_fetch_default})
set(FILE2MD_SPACEMIT_EP_NAME "spacemit-ep-2.0.8-a0-file2md"
    CACHE STRING "Directory name of the File2MD SpacemiT EP runtime")
set(FILE2MD_SPACEMIT_EP_URL
    "https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/${FILE2MD_SPACEMIT_EP_NAME}.tar.gz"
    CACHE STRING "File2MD SpacemiT EP runtime URL")
set(FILE2MD_SPACEMIT_EP_SHA256
    "98661a1db2e6912f266bad1a5bb35d5818f87ad33f9f22631d42a3f7d65bfff6"
    CACHE STRING "SHA-256 of the File2MD SpacemiT EP runtime archive")
set(FILE2MD_THIRDPARTY_DIR
    "$ENV{FILE2MD_THIRDPARTY_DIR}"
    CACHE PATH "Directory containing downloaded File2MD third-party runtimes")
if(NOT FILE2MD_THIRDPARTY_DIR)
    set(FILE2MD_THIRDPARTY_DIR "$ENV{HOME}/.cache/file2md/thirdparty"
        CACHE PATH "Directory containing downloaded File2MD third-party runtimes" FORCE)
endif()
set(FILE2MD_SPACEMIT_EP_ROOT "${FILE2MD_THIRDPARTY_DIR}/${FILE2MD_SPACEMIT_EP_NAME}")

function(_file2md_spacemit_ep_ready output)
    set(_ready ON)
    foreach(_file lib/libspacemit_ep.so.2 lib/libspert.so.1 lib/libonnxruntime.so.1
                  include/onnxruntime/onnxruntime_cxx_api.h)
        if(NOT EXISTS "${FILE2MD_SPACEMIT_EP_ROOT}/${_file}")
            set(_ready OFF)
        endif()
    endforeach()
    set(${output} ${_ready} PARENT_SCOPE)
endfunction()

_file2md_spacemit_ep_ready(FILE2MD_SPACEMIT_EP_READY)
# An explicitly selected ONNX Runtime brings its own EP; do not download.
if(FILE2MD_SPACEMIT_EP_FETCH AND NOT FILE2MD_SPACEMIT_EP_READY
   AND NOT FILE2MD_ORT_ROOT AND NOT FILE2MD_ORT_LIBRARY)
    set(_file2md_ep_archive "${FILE2MD_THIRDPARTY_DIR}/.${FILE2MD_SPACEMIT_EP_NAME}.tar.gz")
    set(_file2md_ep_extract "${FILE2MD_THIRDPARTY_DIR}/.${FILE2MD_SPACEMIT_EP_NAME}.extract")
    file(MAKE_DIRECTORY "${FILE2MD_THIRDPARTY_DIR}")
    file(REMOVE_RECURSE "${_file2md_ep_extract}")
    message(STATUS "Downloading File2MD SpacemiT EP runtime to ${FILE2MD_SPACEMIT_EP_ROOT}")
    file(DOWNLOAD "${FILE2MD_SPACEMIT_EP_URL}" "${_file2md_ep_archive}"
         EXPECTED_HASH "SHA256=${FILE2MD_SPACEMIT_EP_SHA256}"
         STATUS _file2md_ep_status
         SHOW_PROGRESS)
    list(GET _file2md_ep_status 0 _file2md_ep_code)
    if(_file2md_ep_code EQUAL 0)
        file(ARCHIVE_EXTRACT INPUT "${_file2md_ep_archive}" DESTINATION "${_file2md_ep_extract}")
        if(EXISTS "${_file2md_ep_extract}/${FILE2MD_SPACEMIT_EP_NAME}/lib/libspacemit_ep.so.2")
            file(REMOVE_RECURSE "${FILE2MD_SPACEMIT_EP_ROOT}")
            file(RENAME "${_file2md_ep_extract}/${FILE2MD_SPACEMIT_EP_NAME}" "${FILE2MD_SPACEMIT_EP_ROOT}")
        else()
            message(WARNING "SpacemiT EP archive has an unexpected layout; it was not installed")
        endif()
    else()
        message(WARNING "Could not download the SpacemiT EP runtime: ${_file2md_ep_status}")
    endif()
    file(REMOVE "${_file2md_ep_archive}")
    file(REMOVE_RECURSE "${_file2md_ep_extract}")
    _file2md_spacemit_ep_ready(FILE2MD_SPACEMIT_EP_READY)
endif()
if(FILE2MD_SPACEMIT_EP_READY)
    message(STATUS "SpacemiT EP runtime: ${FILE2MD_SPACEMIT_EP_ROOT}")
endif()
