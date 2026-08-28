"""Model preload smoke test for a target with production models installed."""

import sys
import time

import spacemit_file2md as file2md


def main() -> None:
    preset = sys.argv[1] if len(sys.argv) > 1 else "k3-int8"
    events = []
    callback = file2md.File2MDCallback()
    callback.on_model_load(lambda event: events.append(
        (event.model_name, event.status, event.completed_models,
         event.total_models, event.overall_percentage)))

    engine = file2md.File2MDEngine(file2md.File2MDConfig.preset(preset))
    engine.set_callback(callback)
    started = time.monotonic()
    ready = engine.preload_models()
    elapsed = time.monotonic() - started
    states = engine.get_model_states()
    print("ready", ready)
    print("elapsed_seconds", round(elapsed, 3))
    print("states", [(state.model_name, state.status) for state in states])
    print("events", events)
    if not ready or not engine.are_models_ready():
        raise SystemExit("models are not ready")
    if len(states) != 7 or any(state.status != "loaded" for state in states):
        raise SystemExit("unexpected model states")
    engine.shutdown()


if __name__ == "__main__":
    main()
