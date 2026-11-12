import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: str):
        super().__init__(name, sources=[])
        self.source_dir = Path(source_dir).resolve()


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension):
        extension_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        build_dir = ext.source_dir / "build-python"
        build_dir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={os.environ.get('CMAKE_BUILD_TYPE', 'Release')}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DBUILD_PYTHON_BINDINGS=ON",
            "-DFILE2MD_BUILD_EXAMPLES=OFF",
            "-DFILE2MD_BUILD_TESTS=OFF",
            "-DFILE2MD_ENABLE_WEB_CONVERTER=ON",
            f"-DFILE2MD_ORT_ROOT={os.environ.get('FILE2MD_ORT_ROOT', '')}",
            f"-DFILE2MD_ORT_LIBRARY={os.environ.get('FILE2MD_ORT_LIBRARY', '')}",
            f"-DFILE2MD_PDFIUM_LIBRARY={os.environ.get('FILE2MD_PDFIUM_LIBRARY', '')}",
        ]
        try:
            pybind11_dir = subprocess.check_output(
                [sys.executable, "-m", "pybind11", "--cmakedir"], text=True
            ).strip()
            if pybind11_dir:
                cmake_args.append(f"-Dpybind11_DIR={pybind11_dir}")
        except (OSError, subprocess.CalledProcessError):
            pass

        subprocess.check_call(["cmake", "-S", str(ext.source_dir), "-B", str(build_dir), *cmake_args])
        build_args = ["--build", str(build_dir), "--target", "_spacemit_file2md"]
        if self.parallel:
            build_args.extend(["--parallel", str(self.parallel)])
        subprocess.check_call(["cmake", *build_args])

        candidates = sorted(build_dir.rglob("_spacemit_file2md*.so"))
        if not candidates:
            candidates = sorted(build_dir.rglob("_spacemit_file2md*.pyd"))
        if not candidates:
            raise RuntimeError(f"CMake did not produce the Python extension in {build_dir}")
        extension_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[-1], extension_dir / candidates[-1].name)


setup(
    name="spacemit_file2md",
    version="0.1.2",
    description="SpacemiT native document-to-Markdown converter",
    long_description=(Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    # Keep the attribution notice; PDFium is downloaded to the external third-party cache.
    package_data={"spacemit_file2md": ["PDFIUM_LICENSE", "FASTTEXT_LICENSE", "OPENCV_LICENSE", "NUMPY_LICENSE", "MAGIKA_LICENSE", "MINERU_LICENSE"]},
    ext_modules=[CMakeExtension("spacemit_file2md._spacemit_file2md", str(Path(__file__).parent.parent))],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.10",
    install_requires=["xlrd>=2.0.1"],
    zip_safe=False,
)
