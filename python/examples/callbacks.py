"""Callback and lifecycle example."""

import argparse

import spacemit_file2md as file2md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    args = parser.parse_args()

    callback = file2md.File2MDCallback()
    callback.on_model_load(lambda e: print(
        f"model {e.model_name}: {e.status} ({e.progress:.0%})"))
    callback.on_progress(lambda e: print(
        f"page {e.current_page}/{e.total_pages} ({e.percentage:.1f}%)"))
    callback.on_log(lambda e: print(f"[{e.level}] {e.stage}: {e.message}"))
    callback.on_error(lambda message: print(f"ERROR: {message}"))

    engine = file2md.File2MDEngine(file2md.File2MDConfig.preset("k3-int8"))
    engine.set_callback(callback)
    result = engine.convert(args.source)
    print(f"success={result.success}, pages={result.page_count}")
    engine.shutdown()


if __name__ == "__main__":
    main()
