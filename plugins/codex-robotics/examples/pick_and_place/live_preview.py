"""Send live simulation state to a local, interactive 3D viewer."""

from contextlib import contextmanager
import threading
import time

import mujoco


@contextmanager
def preview(model, backend, *, interval, title):
    """Yield a per-frame callback; the controller retains ownership of its state."""
    if backend is None:
        yield None
        return

    display_data = mujoco.MjData(model)
    mujoco.mj_forward(model, display_data)
    if backend == "studio":
        try:
            from mujoco.studio import launch_native, viewer_protocol
        except ImportError as error:
            raise RuntimeError("Studio preview needs a Python environment with mujoco-studio installed") from error

        config = viewer_protocol.ViewerConfig(title=f"Codex Robotics — {title}", gfx="opengl_software")
        with launch_native.launch(config) as handle:
            handle.set_model(model, data=display_data)

            def update(frame, signature):
                if not handle.is_running():
                    return False
                mujoco.mj_setState(model, display_data, frame, signature)
                mujoco.mj_forward(model, display_data)
                handle.sync()
                return True

            yield paced(update, interval)
    else:
        from mujoco import viewer

        threads = set(threading.enumerate())
        window = viewer.launch_passive(model, display_data)
        viewer_threads = [
            thread for thread in threading.enumerate()
            if thread not in threads and thread.name.endswith("(_launch_internal)")
        ]
        try:
            with window.lock():
                window.cam.lookat[:] = model.stat.center
                window.cam.distance = model.stat.extent
                window.cam.azimuth = 125
                window.cam.elevation = -31

            def update(frame, signature):
                if not window.is_running():
                    return False
                with window.lock():
                    mujoco.mj_setState(model, display_data, frame, signature)
                    mujoco.mj_forward(model, display_data)
                window.sync()
                return True

            yield paced(update, interval)
        finally:
            window.close()
            # The passive viewer closes asynchronously. Keep Python and its
            # graphics bindings alive until the native viewer thread exits.
            for thread in viewer_threads:
                thread.join(timeout=5)


def paced(update, interval):
    frame_time = time.monotonic()
    active = True

    def emit(frame, signature):
        nonlocal frame_time, active
        if active:
            active = update(frame, signature)
            if active:
                time.sleep(max(0, frame_time + interval - time.monotonic()))
                frame_time = time.monotonic()
        return active

    return emit
