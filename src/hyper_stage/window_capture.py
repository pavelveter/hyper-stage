"""macOS window capture producer.

Owns all capture resources on its own thread and publishes immutable frames
into a ``LatestWindowFrame`` mailbox. Capture runs through a small Swift helper
compiled on first use (ScreenCaptureKit), so no PyObjC runtime is required.
"""

import os
import subprocess
import tempfile
import threading
import time

import numpy as np

from hyper_stage.framebus import WindowFrameEnvelope

_SWIFT_SOURCE = r'''
import ScreenCaptureKit
import CoreMedia
import Foundation

let args = CommandLine.arguments
guard args.count >= 5 else {
    fputs("usage: capture <window_id> <width> <height> <fps>\n", stderr)
    exit(1)
}
guard let windowId = UInt32(args[1]) else { fputs("bad window id\n", stderr); exit(1) }
guard let width = Int(args[2]), let height = Int(args[3]), let fps = Int(args[4]) else {
    fputs("bad dimensions\n", stderr); exit(1)
}

class Output: NSObject, SCStreamOutput {
    let out = FileHandle.standardOutput
    var width: Int = 0
    var height: Int = 0
    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        for y in 0..<height {
            let rowPtr = base.advanced(by: y * bpr)
            let rowData = Data(bytes: rowPtr, count: width * 4)
            out.write(rowData)
        }
    }
}

let sem = DispatchSemaphore(value: 0)
Task {
    do {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let target = content.windows.first(where: { $0.windowID == windowId }) else {
            fputs("window not found\n", stderr); exit(1)
        }
        let display = content.displays.first!
        let others = content.windows.filter { $0.windowID != windowId }
        let filter = SCContentFilter(display: display, excludingWindows: others)
        let config = SCStreamConfiguration()
        config.width = width
        config.height = height
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.sourceRect = target.frame
        config.minimumFrameInterval = CMTime(value: 1, timescale: Int32(fps))
        config.queueDepth = 5
        let stream = SCStream(filter: filter, configuration: config, delegate: nil)
        let output = Output()
        output.width = width
        output.height = height
        try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: DispatchQueue.global())
        try await stream.startCapture()
        fputs("READY \(width) \(height)\n", stderr)
        fflush(stderr)
        while true {
            try await Task.sleep(nanoseconds: 1_000_000_000)
        }
    } catch {
        fputs("error \(error)\n", stderr)
        exit(1)
    }
}
sem.wait()
'''

_SWIFT_BINARY = None


def _bundled_binary_path():
    candidate = os.path.join(os.path.dirname(__file__), "hyper_stage_capture")
    if os.path.exists(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return None


def _ensure_swift_capture_binary():
    global _SWIFT_BINARY
    if _SWIFT_BINARY and os.path.exists(_SWIFT_BINARY):
        return _SWIFT_BINARY
    bundled = _bundled_binary_path()
    if bundled:
        _SWIFT_BINARY = bundled
        return bundled
    tmpdir = tempfile.gettempdir()
    src_path = os.path.join(tmpdir, "hyper_stage_capture.swift")
    bin_path = os.path.join(tmpdir, "hyper_stage_capture")
    with open(src_path, "w") as f:
        f.write(_SWIFT_SOURCE)
    try:
        subprocess.run(
            ["swiftc", "-O", src_path, "-o", bin_path],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception:
        raise RuntimeError(
            "window capture helper unavailable: install Xcode Command Line Tools "
            "(swiftc) or use a build that bundles hyper_stage_capture"
        )
    _SWIFT_BINARY = bin_path
    return bin_path


def sck_available():
    """Return True when the capture helper binary or swiftc is available."""
    if _bundled_binary_path() is not None:
        return True
    try:
        subprocess.run(["swiftc", "--version"], capture_output=True, check=True)
        return True
    except Exception:
        return False


def _list_windows_swift():
    """Enumerate on-screen windows via CoreGraphics."""
    import json

    code = (
        "import CoreGraphics\n"
        "import Foundation\n"
        "let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String:Any]] ?? []\n"
        "var out: [[String:Any]] = []\n"
        "for w in info {\n"
        "  let id = w[kCGWindowNumber as String] as? Int ?? 0\n"
        "  let owner = w[kCGWindowOwnerName as String] as? String ?? \"\"\n"
        "  let title = w[kCGWindowName as String] as? String ?? \"\"\n"
        "  let bounds = w[kCGWindowBounds as String] as? [String:CGFloat] ?? [:]\n"
        "  let width = Int(bounds[\"Width\"] ?? 0)\n"
        "  let height = Int(bounds[\"Height\"] ?? 0)\n"
        "  if width < 100 || height < 100 { continue }\n"
        "  if owner == \"Window Server\" || owner == \"Dock\" { continue }\n"
        "  out.append([\"window_id\":id,\"app_name\":owner,\"title\":title,\"width\":width,\"height\":height,\"bundle_id\":\"\"])\n"
        "}\n"
        "let data = try! JSONSerialization.data(withJSONObject: out)\n"
        "print(String(data: data, encoding: .utf8)!)\n"
    )
    try:
        result = subprocess.run(
            ["swift", "-e", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return []
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout.strip() or "[]")
    except Exception:
        return []
    windows = []
    for item in data:
        windows.append({
            "window_id": item.get("window_id"),
            "app_name": item.get("app_name", ""),
            "bundle_id": item.get("bundle_id", ""),
            "title": item.get("title", ""),
            "width": item.get("width", 0),
            "height": item.get("height", 0),
        })
    return windows


def list_windows():
    """Enumerate shareable windows via CoreGraphics/Swift."""
    return _list_windows_swift()


list_capture_windows = list_windows
enumerate_windows = list_windows
get_window_list = list_windows


class WindowCaptureWorker(threading.Thread):
    """Producer thread for window frames. Never blocks on consumers."""

    MAX_CONSECUTIVE_ERRORS = 30

    def __init__(self, cfg, frames=None, stop_event=None, on_ready=None,
                 on_error=None, cap_factory=None, capture_factory=None,
                 factory=None, window_frames=None, mailbox=None,
                 window_id=None, target_window=None, **kwargs):
        super().__init__(name="hyper-stage-window-capture", daemon=True)
        self.cfg = cfg if cfg is not None else {}
        self.frames = (
            frames if frames is not None else
            (window_frames if window_frames is not None else
             (mailbox if mailbox is not None else kwargs.get("mailbox")))
        )
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self._on_ready = on_ready
        self._on_error = on_error
        self._factory = (
            cap_factory or capture_factory or factory or kwargs.get("cap_factory")
            or kwargs.get("capture_factory") or kwargs.get("factory")
        )
        self._ready = threading.Event()
        self._reads = 0
        self._failures = 0
        self._consecutive_errors = 0
        self._sequence = 0
        self._capture = None
        self.window_id = (
            window_id if window_id is not None else
            (target_window if target_window is not None else
             self.cfg.get("window_id") if isinstance(self.cfg, dict) else None)
        )
        if window_id is None and "window_id" in kwargs:
            self.window_id = kwargs["window_id"]
        self._status = "idle"
        self._error = None
        self._proc = None

    def wait_ready(self, timeout=None):
        if timeout is None:
            self._ready.wait()
            return self._ready.is_set()
        return self._ready.wait(timeout)

    def stats(self):
        base = {
            "window_capture_reads": self._reads,
            "window_capture_failures": self._failures,
            "window_capture_sequence": self._sequence,
            "window_capture_status": self._status,
        }
        if self._error is not None:
            base["window_capture_error"] = str(self._error)
            base["error"] = str(self._error)
        if self.frames is not None:
            try:
                base.update(self.frames.stats())
            except Exception:
                pass
        return base

    @property
    def status(self):
        return self._status

    @property
    def error(self):
        return self._error

    def _open_capture(self):
        if self._factory is not None:
            return self._factory()
        raise RuntimeError("no capture factory available")

    def _read_frame(self, capture):
        if hasattr(capture, "read"):
            result = capture.read()
            if isinstance(result, tuple):
                if len(result) == 2:
                    ok, frame = result
                    wid = self.window_id
                elif len(result) >= 3:
                    ok, frame, wid = result[0], result[1], result[2]
                else:
                    ok, frame = result[0], result[1]
                    wid = self.window_id
                return ok, frame, wid
        if hasattr(capture, "frame"):
            frame = capture.frame
            return (frame is not None), frame, self.window_id
        if callable(capture):
            result = capture()
            if isinstance(result, tuple):
                return result[0], result[1], (result[2] if len(result) > 2 else self.window_id)
            return True, result, self.window_id
        return False, None, self.window_id

    def _release_capture(self, capture):
        for name in ("release", "stop", "close"):
            fn = getattr(capture, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break

    def _run_fake(self):
        try:
            self._capture = self._open_capture()
            self._status = "running"
            while not self.stop_event.is_set():
                ok, frame, wid = self._read_frame(self._capture)
                if (
                    not ok
                    or frame is None
                    or not isinstance(frame, np.ndarray)
                    or frame.ndim < 2
                ):
                    self._failures += 1
                    self._consecutive_errors += 1
                    if self._consecutive_errors > self.MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError("window capture stopped delivering frames")
                    time.sleep(0.005)
                    continue
                frame = np.ascontiguousarray(frame)
                try:
                    frame.setflags(write=False)
                except Exception:
                    pass
                captured = time.monotonic()
                self._sequence += 1
                wid = wid if wid is not None else self.window_id
                source_size = (int(frame.shape[1]), int(frame.shape[0]))
                envelope = WindowFrameEnvelope(
                    frame, self._sequence, captured, window_id=wid,
                    source_size=source_size,
                )
                if self.frames is not None:
                    self.frames.publish(envelope)
                self._reads += 1
                self._consecutive_errors = 0
                if not self._ready.is_set():
                    self._ready.set()
                    if self._on_ready:
                        self._on_ready()
            self._status = "stopped"
        except Exception as exc:
            self._error = exc
            self._status = "error"
            if self._on_error:
                self._on_error(exc)
            else:
                print(f"warning: window capture worker stopped: {exc}")
        finally:
            if self._capture is not None:
                self._release_capture(self._capture)
                self._capture = None
            self._ready.set()

    def _run_swift(self):
        import subprocess
        try:
            out_w = int(self.cfg.get("out_w", 640)) if isinstance(self.cfg, dict) else 640
            out_h = int(self.cfg.get("out_h", 360)) if isinstance(self.cfg, dict) else 360
            fps = int(self.cfg.get("fps", 30)) if isinstance(self.cfg, dict) else 30
            width = min(out_w, 1280)
            height = min(out_h, 720)
            binary = _ensure_swift_capture_binary()
            proc = subprocess.Popen(
                [binary, str(self.window_id), str(width), str(height), str(fps)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._proc = proc
            frame_size = width * height * 4
            self._status = "running"
            if not self._ready.is_set():
                self._ready.set()
                if self._on_ready:
                    self._on_ready()
            while not self.stop_event.is_set():
                if proc.poll() is not None:
                    break
                data = proc.stdout.read(frame_size)
                if len(data) < frame_size:
                    break
                arr = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
                frame = arr[:, :, :3].copy()
                frame.setflags(write=False)
                self._publish_swift_frame(frame, width, height)
            self._status = "stopped"
        except Exception as exc:
            self._error = exc
            self._status = "error"
            if self._on_error:
                self._on_error(exc)
            else:
                print(f"warning: window capture worker stopped: {exc}")
        finally:
            proc = getattr(self, "_proc", None)
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self._ready.set()

    def _publish_swift_frame(self, frame, width, height):
        import time
        self._sequence += 1
        captured = time.monotonic()
        envelope = WindowFrameEnvelope(
            frame, self._sequence, captured,
            window_id=self.window_id,
            source_size=(width, height),
        )
        if self.frames is not None:
            self.frames.publish(envelope)
        self._reads += 1
        self._consecutive_errors = 0
        self._status = "running"

    def run(self):
        if self._factory is not None:
            self._run_fake()
            return
        self._run_swift()

    def stop(self):
        self.stop_event.set()
        if self.frames is not None and hasattr(self.frames, "wake"):
            try:
                self.frames.wake.set()
            except Exception:
                pass

    def join(self, timeout=None):
        super().join(timeout=timeout)


WindowCapture = WindowCaptureWorker


def permission_granted():
    return sck_available()