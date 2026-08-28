"""Small wheel smoke example for local files and webpage URLs."""

import argparse

import spacemit_file2md as file2md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="local path or http(s) URL")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--no-web-image-ocr", action="store_true")
    args = parser.parse_args()

    config = file2md.File2MDConfig.preset("k3-int8")
    config.output_dir = args.output_dir
    options = file2md.ConvertOptions()
    options.web_image_ocr = not args.no_web_image_ocr
    engine = file2md.File2MDEngine(config)
    result = engine.convert(args.source, options)
    if not result.success:
        raise SystemExit(result.error)
    print(result.markdown)
    print(f"\nArtifacts: {result.output_directory}")
    engine.shutdown()


if __name__ == "__main__":
    main()
