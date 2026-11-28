"""Thread-safe runtime state shared by the TUI and the video thread."""

import threading


class SharedState:
    """Thread-safe runtime state shared by the TUI and the video thread.

    Tunable values and telemetry live behind one lock. The baked LUT table is
    kept apart: the UI's background worker swaps it in while the video thread
    picks it up on the next frame. A revision counter tracks unsaved changes so
    the periodic autosave can never drop an edit made while it was writing.
    """

    TUNABLE = (
        "cam_flip",
        "text_enabled",
        "text_string",
        "text_font_face",
        "text_font_scale",
        "text_thickness",
        "text_padding",
        "text_color_start",
        "text_color_end",
        "tracking_enabled",
        "zoom",
        "position_response_time",
        "position_damping",
        "position_deadband",
        "zoom_in_response_time",
        "zoom_out_response_time",
        "zoom_measurement_smoothing",
        "zoom_deadzone",
        "detection_timeout",
        "max_measurement_change",
        "lut_enabled",
        "lut_file",
        "lut_scale",
        "sharpen_enabled",
        "sharpen_strength",
        "shader_enabled",
        "shader_file",
        "time_loop_enabled",
        "deep_fry_enabled",
        "magic_loop_enabled",
        "pip_enabled",
        "pip_image",
        "pip_flip",
        "pip_corner",
        "window_pip_enabled",
        "window_capture_enabled",
        "pip_source",
        "window_id",
    )

    def __init__(self, cfg):
        self._lock = threading.Lock()
        self._values = {key: cfg[key] for key in self.TUNABLE}
        if not self._values.get("window_id"):
            self._values["window_pip_enabled"] = False
            self._values["pip_source"] = "image"
        self._telemetry = {
            "fps": 0.0,
            "capture_fps": 0.0,
            "render_fps": 0.0,
            "zoom": float(cfg["zoom"]),
            "tracking": False,
            "device": "starting",
            "status": "starting",
        }
        self._lut_table = None
        self._pip_frame = None
        self._window_id = None
        self._window_target = None
        self._available_windows = []
        self._window_capture_status = "idle"
        self._window_capture_error = None
        self._window_capture_telemetry = {}
        self._revision = 0
        self._saved_revision = 0

    def snapshot(self):
        """Copy of the tunable values for one frame of the video thread."""
        with self._lock:
            return dict(self._values)

    def update(self, **values):
        """Set tunable values and mark the config dirty."""
        unknown = set(values) - set(self.TUNABLE)
        if unknown:
            raise KeyError(f"unknown tunable setting: {sorted(unknown)[0]}")
        with self._lock:
            for key, value in values.items():
                if self._values[key] != value:
                    self._values[key] = value
                    self._revision += 1

    def config(self, base):
        """Copy of base config with the current tunable values applied."""
        merged = dict(base)
        with self._lock:
            merged.update(self._values)
        return merged

    def telemetry(self):
        """Copy of the read-only counters published by the video thread."""
        with self._lock:
            return dict(self._telemetry)

    def set_telemetry(self, **values):
        """Publish counters for the UI; never marks the config dirty."""
        with self._lock:
            self._telemetry.update(values)

    @property
    def lut_table(self):
        """Currently active baked LUT table, or None."""
        with self._lock:
            return self._lut_table

    def set_lut_table(self, table):
        """Replace the active baked LUT table (cheap; consumes a reference)."""
        with self._lock:
            self._lut_table = table

    @property
    def pip_frame(self):
        """Decoded PiP background image pre-fitted to the output size, or None."""
        with self._lock:
            return self._pip_frame

    def set_pip_frame(self, frame):
        """Replace the active PiP background frame (cheap; consumes a reference)."""
        with self._lock:
            self._pip_frame = frame

    # --- window capture state --------------------------------------------

    @property
    def window_id(self):
        with self._lock:
            return self._window_id

    @property
    def selected_window_id(self):
        return self.window_id

    @property
    def target_window(self):
        with self._lock:
            return self._window_target

    @property
    def selected_window(self):
        return self.target_window

    @property
    def available_windows(self):
        with self._lock:
            return list(self._available_windows)

    @property
    def window_capture_status(self):
        with self._lock:
            return self._window_capture_status

    @property
    def window_capture_error(self):
        with self._lock:
            return self._window_capture_error

    @property
    def window_capture_telemetry(self):
        with self._lock:
            return dict(self._window_capture_telemetry)

    def set_window_id(self, window_id):
        with self._lock:
            self._window_id = window_id
            if self._window_target is not None and isinstance(self._window_target, dict):
                self._window_target["window_id"] = window_id

    def select_window(self, window_id, target=None):
        with self._lock:
            self._window_id = window_id
            if target is not None:
                self._window_target = target
            elif isinstance(window_id, dict):
                self._window_target = dict(window_id)
                wid = window_id.get("window_id") if isinstance(window_id, dict) else None
                if wid is not None:
                    self._window_id = wid

    def set_selected_window(self, window_id, target=None):
        self.select_window(window_id, target)

    def set_selected_window_id(self, window_id):
        self.set_window_id(window_id)

    def set_available_windows(self, windows):
        with self._lock:
            self._available_windows = list(windows or [])

    def update_available_windows(self, windows):
        self.set_available_windows(windows)

    def set_window_capture_status(self, status, error=None):
        with self._lock:
            self._window_capture_status = status
            if error is not None:
                self._window_capture_error = error

    def set_window_status(self, status, error=None):
        self.set_window_capture_status(status, error)

    def set_window_capture_error(self, error):
        with self._lock:
            self._window_capture_error = error

    def set_window_capture_telemetry(self, **values):
        with self._lock:
            self._window_capture_telemetry.update(values)

    def window_snapshot(self):
        with self._lock:
            return {
                "window_id": self._window_id,
                "window_target": self._window_target,
                "available_windows": list(self._available_windows),
                "window_capture_status": self._window_capture_status,
                "window_capture_error": self._window_capture_error,
                "window_capture_telemetry": dict(self._window_capture_telemetry),
            }

    def pending_revision(self):
        """Revision to save, or None when everything is already persisted."""
        with self._lock:
            if self._revision == self._saved_revision:
                return None
            return self._revision

    def mark_saved(self, revision):
        """Record a successful save without hiding edits made during the write."""
        with self._lock:
            if revision == self._revision:
                self._saved_revision = revision
