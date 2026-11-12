# AI SDK integration boundaries

Reviewed on 2026-11-06 against:

- `spacemit-com/ai-sdk` at `5a85108` (submodules and public API entry points).
- `spacemit-com/model-zoo-asr` at
  `e287d2c6e417f0626ec6dafa47ef5e4f69168db1` (C++ adapter, Python bindings,
  CMake and wheel layout).
- File2MD baseline `f869c5d`.

## Preserved contracts

The user has explicitly frozen `include/`. Quality improvements must keep
`include/file2md_service.h` byte-for-byte unchanged. Keep its public types,
default arguments, PIMPL ownership and `SpacemiT` namespace intact. Do not
expose OpenCV, ONNX Runtime, model-specific structures or Python types there.

Keep the existing Python package `spacemit_file2md`, extension
`_spacemit_file2md`, class names, properties, methods, enum values and callback
arguments. Blocking inference releases the GIL; callbacks acquire it before
accessing Python objects. Improvements to inference must continue to work
through both the C++ adapter and the Python binding.

Keep the `file2md` CMake target, `File2MD::file2md` alias, public include install,
`BUILD_PYTHON_BINDINGS`, the component `package.xml`, and the PEP 517 wheel entry
under `python/`. SDK wheel builds discover `python/pyproject.toml` and invoke the
selected Python interpreter. Do not add a dependency on the MinerU Python
package to the native inference path.

ASR has two adapters: its public C++ facade uses `asr_service.h`, while its
pybind extension wraps internal `asr::*` classes and a Python facade. This is
an implementation example, not a requirement to rewrite File2MD's existing
working direct binding to its public facade.

## Internal optimization scope

Model preprocessing, output decoding, OCR geometry, block assignment,
paragraph assembly and Markdown rendering belong under `src/`. Their internal
headers can change without changing the public service header. Add regression
tests for a demonstrated output difference before changing these stages.

Compare the same model bytes, source page pixels, parse method, language and
feature options. Check model tensors and intermediate blocks before judging
the final Markdown. Report CPU checks separately from SpacemiT EP checks.

## Integration follow-up

The SDK root currently has no File2MD submodule. Registration is a separate
integration change. No SDK submodule pointer or published wheel is changed by
this quality work.

ASR copies its Python facade into the CMake build package directory. File2MD
currently places only the extension there; the supported wheel path packages
the facade through setuptools. Direct CMake-tree Python import should be
verified when enabling that SDK development workflow. It does not require
changing the public header.
