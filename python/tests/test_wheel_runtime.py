"""Runtime smoke test for an installed wheel.

Usage: python test_wheel_runtime.py /path/to/input.pdf
"""

import sys

import spacemit_file2md as file2md


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_wheel_runtime.py SOURCE")
    model_events = []
    progress_events = []
    log_events = []
    callback = file2md.File2MDCallback()
    callback.on_model_load(lambda event: model_events.append(
        (event.model_name, event.status, event.progress)))
    callback.on_progress(lambda event: progress_events.append(
        (event.current_page, event.total_pages)))
    callback.on_log(lambda event: log_events.append(event.message))

    config = file2md.File2MDConfig.preset("cpu")
    config.output_dir = "/tmp/file2md-wheel-runtime-output"
    engine = file2md.File2MDEngine(config)
    engine.set_callback(callback)
    result = engine.convert(sys.argv[1])
    print("success", result.success)
    print("pages", result.page_count)
    print("markdown_length", len(result.markdown))
    print("model_events", model_events)
    print("progress_events", progress_events[-3:])
    print("log_count", len(log_events))
    if not result.success:
        raise SystemExit(result.error)
    engine.shutdown()


if __name__ == "__main__":
    main()
