"""
Unit tests for AudioMonitor class.

This test suite covers all functionality of the audio monitoring system,
including initialization, threading, level computation, threshold detection,
callback mechanisms, smoothing, and context management.
"""

import pytest
import numpy as np
import threading
import time
from unittest.mock import patch, MagicMock, call
from typing import List

import sys
import os
import wave

# audio_monitor imports arduino.app_peripherals.microphone at module load.
# python/dev supplies a stub `arduino` package for exactly this (see
# state_machine_test). This used to plant MagicMocks in sys.modules['arduino']
# instead, which poisoned every test module imported after this one: the
# MagicMock is not a package, so `from arduino.app_utils import Bridge` in
# vesc.py then failed with "'arduino' is not a package".
HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.join(HERE, "dev"), HERE):
  if path not in sys.path:
    sys.path.insert(0, path)

from audio_monitor import AudioMonitor
from audio_spectrum import BEEP_LINES_HZ, FERROUS_LINES_HZ

# Failure guard for the lifecycle tests' Event waits and joins. A passing
# test never waits this long; it only bounds how long a broken one hangs.
GUARD_S = 5.0


class FakeClock:
  """A clock the test advances by hand, passed to AudioMonitor as time_fn.

  Starts well above 0 because the monitor's debounce compares against an
  initial _last_event_ts of 0.0.
  """

  def __init__(self, start=1000.0):
    self.t = float(start)

  def __call__(self):
    return self.t

  def advance(self, dt):
    self.t += dt


def _clocked_stream(chunks, clock, step):
  """Yield each chunk after advancing the fake clock by `step` seconds."""
  for chunk in chunks:
    if clock is not None:
      clock.advance(step)
    yield chunk


def _run_to_completion(monitor, mock_mic, chunks, clock=None, step=0.01):
  """Drive the monitor's capture loop synchronously over a finite stream.

  No thread: _run() is called on the test's own thread and returns once the
  stream is exhausted, so every callback and state change has already
  happened when this returns.
  """
  mock_mic.stream.return_value = _clocked_stream(chunks, clock, step)
  monitor._mic = mock_mic
  monitor._run()


def _blocking_stream(chunk, monitor, first_read):
  """Endless fake mic stream for the threaded lifecycle tests.

  Yields one chunk, then signals `first_read` (the capture thread has asked
  for the next chunk, so the first one is fully processed) and blocks until
  the monitor is told to stop, instead of sleeping in a loop. After stop()
  sets the event it yields once more so the capture loop sees the flag.
  """
  while True:
    yield chunk
    first_read.set()
    monitor._stop.wait(GUARD_S)


class TestAudioMonitor:
  """Test the AudioMonitor class."""
  
  def setup_method(self):
    """Set up test fixtures before each test method."""
    # Mock the Microphone class to avoid hardware dependencies
    self.mic_patcher = patch('audio_monitor.Microphone')
    self.mock_mic_class = self.mic_patcher.start()
    self.mock_mic = MagicMock()
    self.mock_mic_class.return_value = self.mock_mic
    
    # Create a mock stream that yields test audio chunks
    self.audio_chunks = []
    self.mock_mic.stream.return_value = iter(self.audio_chunks)
    
    # Track callback calls
    self.rise_calls = []
    self.fall_calls = []
    
    # Reset mock call counts
    self.mock_mic_class.reset_mock()
    self.mock_mic.reset_mock()
    
  def teardown_method(self):
    """Clean up after each test method."""
    self.mic_patcher.stop()
    
  def _create_audio_chunk(self, samples: List[float], channels: int = 1) -> np.ndarray:
    """Helper to create test audio chunks."""
    if channels == 1:
      return np.array(samples, dtype=np.int16)
    else:
      return np.array([samples] * channels).T.astype(np.int16)
  
  def _on_rise_callback(self, level: float, timestamp: float):
    """Test callback for rise events."""
    self.rise_calls.append((level, timestamp))
    
  def _on_fall_callback(self, level: float, timestamp: float):
    """Test callback for fall events."""
    self.fall_calls.append((level, timestamp))

  def _start_blocking(self, monitor, level=1000):
    """Start `monitor` on an endless stream and wait until it has read it.

    Returns once the capture thread has processed its first chunk, so the
    thread is known to be up and running when the test continues.
    """
    first_read = threading.Event()
    self.mock_mic.stream.return_value = _blocking_stream(
      self._create_audio_chunk([level]), monitor, first_read)
    monitor.start()
    assert first_read.wait(GUARD_S), "capture thread never read the stream"
  
  def test_default_initialization(self):
    """Test that default parameters are set correctly."""
    monitor = AudioMonitor()
    
    # The runtime's "first USB mic" shorthand; the bare "USB_MIC_1" string
    # is rejected by python-apps-base 0.13.
    assert monitor.device == "usb:1"
    assert monitor.channels == 1
    assert monitor.mode == "peak"
    assert monitor.threshold == 10000.0
    assert monitor.on_rise is None
    assert monitor.on_fall is None
    assert monitor.min_event_interval == 0.2
    assert monitor.sleep_between_chunks == 0.01
    assert monitor.smoothing_alpha is None
    assert not monitor._above
    assert monitor._last_event_ts == 0.0
    assert monitor._last_level == None
    # Untouched by tests: production reads the wall clock
    assert monitor.time_fn is time.time
  
  def test_custom_initialization(self):
    """Test custom parameter initialization."""
    def test_callback(level, ts):
      pass
      
    monitor = AudioMonitor(
      device="TEST_DEVICE",
      channels=2,
      mode="rms",
      threshold=5000.0,
      on_rise=test_callback,
      on_fall=test_callback,
      min_event_interval=0.1,
      sleep_between_chunks=0.005,
      smoothing_alpha=0.3
    )
    
    assert monitor.device == "TEST_DEVICE"
    assert monitor.channels == 2
    assert monitor.mode == "rms"
    assert monitor.threshold == 5000.0
    assert monitor.on_rise == test_callback
    assert monitor.on_fall == test_callback
    assert monitor.min_event_interval == 0.1
    assert monitor.sleep_between_chunks == 0.005
    assert monitor.smoothing_alpha == 0.3
  
  def test_start_initializes_microphone(self):
    """Test that start() initializes the microphone correctly."""
    monitor = AudioMonitor(device="TEST_DEVICE", channels=2, sleep_between_chunks=0)
    # Starts on a stream that keeps running until stop()
    self._start_blocking(monitor)
    
    self.mock_mic_class.assert_called_once_with(device="TEST_DEVICE", channels=2)
    self.mock_mic.start.assert_called_once()
    assert monitor._thread is not None
    assert monitor._thread.is_alive()
    assert monitor.is_alive()
    
    monitor.stop()
    assert not monitor.is_alive()
  
  def test_start_multiple_calls_no_ops(self):
    """Test that multiple start() calls are no-ops if already running."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    # Starts on a stream that keeps running until stop()
    self._start_blocking(monitor)
    first_thread = monitor._thread
    
    # Second start should be a no-op
    monitor.start()
    assert monitor._thread is first_thread
    
    # Microphone should only be initialized once
    self.mock_mic_class.assert_called_once()
    self.mock_mic.start.assert_called_once()
    
    monitor.stop()
  
  def test_start_handles_microphone_error(self):
    """Test that start() handles microphone initialization errors gracefully."""
    self.mock_mic_class.side_effect = Exception("Microphone error")
    
    monitor = AudioMonitor()
    monitor.start()
    
    # Should not crash, thread should not be started
    assert monitor._thread is None
  
  def test_stop_cleans_up_resources(self):
    """Test that stop() properly cleans up resources."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    # Wait for the thread to start and read the stream
    self._start_blocking(monitor)
    thread = monitor._thread
    
    monitor.stop()
    assert not thread.is_alive()
    
    # Should stop microphone and clean up thread
    # Note: stop() is called twice - once in stop() method and once in _run() finally block
    assert self.mock_mic.stop.call_count >= 1
    assert monitor._mic is None
    assert monitor._thread is None
  
  def test_stop_without_start(self):
    """Test that stop() works even if start() was never called."""
    monitor = AudioMonitor()
    monitor.stop()  # Should not crash
    
    assert monitor._mic is None
    assert monitor._thread is None
  
  def test_set_audio_threshold(self):
    """Test setting the audio threshold."""
    monitor = AudioMonitor(threshold=1000.0)
    assert monitor.threshold == 1000.0
    
    monitor.set_audio_threshold(5000.0)
    assert monitor.threshold == 5000.0
  
  def test_compute_level_peak_mode(self):
    """Test level computation in peak mode."""
    monitor = AudioMonitor(mode="peak")
    
    # Test with mono audio
    chunk = self._create_audio_chunk([1000, -2000, 500, -1500])
    level = monitor._compute_level(chunk)
    assert level == 2000.0  # max(abs([1000, -2000, 500, -1500]))
    
    # Test with stereo audio (should collapse to mono)
    chunk_stereo = self._create_audio_chunk([1000, -2000, 500, -1500], channels=2)
    level_stereo = monitor._compute_level(chunk_stereo)
    assert level_stereo == 2000.0
  
  def test_compute_level_rms_mode(self):
    """Test level computation in RMS mode."""
    monitor = AudioMonitor(mode="rms")
    
    # Test with known values: [1000, -2000, 500, -1500]
    # RMS = sqrt(mean([1000^2, 2000^2, 500^2, 1500^2]))
    # RMS = sqrt(mean([1000000, 4000000, 250000, 2250000]))
    # RMS = sqrt(7500000/4) = sqrt(1875000) ≈ 1369.3
    chunk = self._create_audio_chunk([1000, -2000, 500, -1500])
    level = monitor._compute_level(chunk)
    expected_rms = np.sqrt(np.mean(np.array([1000, -2000, 500, -1500], dtype=np.float32) ** 2))
    assert abs(level - expected_rms) < 0.1
  
  def test_compute_level_invalid_mode(self):
    """Test that invalid mode raises ValueError."""
    monitor = AudioMonitor(mode="invalid")
    
    chunk = self._create_audio_chunk([1000, -2000])
    with pytest.raises(ValueError, match="Unsupported mode: invalid"):
      monitor._compute_level(chunk)
  
  def test_compute_level_empty_chunk(self):
    """Test level computation with empty chunk."""
    monitor = AudioMonitor(mode="peak")
    
    chunk = np.array([])
    level = monitor._compute_level(chunk)
    assert level == 0.0
  
  def test_smoothing_functionality(self):
    """Test exponential smoothing of audio levels."""
    monitor = AudioMonitor(mode="peak", smoothing_alpha=0.5)
    
    # First chunk
    chunk1 = self._create_audio_chunk([1000])
    level1 = monitor._compute_level(chunk1)
    assert level1 == 1000.0  # No previous level to smooth with
    
    # Second chunk with smoothing
    chunk2 = self._create_audio_chunk([2000])
    level2 = monitor._compute_level(chunk2)
    expected = 0.5 * 2000.0 + 0.5 * 1000.0  # alpha * current + (1-alpha) * previous
    assert level2 == expected
    
    # Third chunk
    chunk3 = self._create_audio_chunk([3000])
    level3 = monitor._compute_level(chunk3)
    expected = 0.5 * 3000.0 + 0.5 * expected
    assert level3 == expected
  
  def test_threshold_crossing_rise_event(self):
    """Test threshold crossing detection for rise events."""
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=self._on_rise_callback,
      min_event_interval=0.0,  # No debouncing for test
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    # Create audio chunks that cross threshold
    chunks = [
      self._create_audio_chunk([1000]),  # Below threshold
      self._create_audio_chunk([2000]),  # Above threshold - should trigger rise
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock)
    
    assert len(self.rise_calls) == 1
    assert self.rise_calls[0][0] == 2000.0  # Level
    # The edge was recorded. is_above() itself reads False here because the
    # finite stream has ended and no capture thread is running: a dead
    # monitor never reports metal (see test_is_above_state_tracking).
    assert monitor._above is True
    assert monitor.is_above() is False
  
  def test_threshold_crossing_fall_event(self):
    """Test threshold crossing detection for fall events."""
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_fall=self._on_fall_callback,
      min_event_interval=0.0,  # No debouncing for test
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    # Create audio chunks that cross threshold
    chunks = [
      self._create_audio_chunk([2000]),  # Above threshold
      self._create_audio_chunk([1000]),  # Below threshold - should trigger fall
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock)
    
    assert len(self.fall_calls) == 1
    assert self.fall_calls[0][0] == 1000.0  # Level
    assert monitor._above is False
    assert monitor.is_above() is False
  
  def test_debouncing_prevents_rapid_events(self):
    """Test that debouncing prevents rapid threshold crossing events."""
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=self._on_rise_callback,
      on_fall=self._on_fall_callback,
      min_event_interval=0.1,  # 100ms debouncing
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    # Create rapid threshold crossings, 10ms apart on the fake clock
    chunks = [
      self._create_audio_chunk([1000]),  # Below
      self._create_audio_chunk([2000]),  # Above - first rise
      self._create_audio_chunk([1000]),  # Below - should be ignored (too soon)
      self._create_audio_chunk([2000]),  # Above - should be ignored (too soon)
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock, step=0.01)
    
    # Should only have one rise event due to debouncing
    assert len(self.rise_calls) == 1
    assert len(self.fall_calls) == 0

  def test_debounce_allows_event_after_interval(self):
    """A crossing that arrives after min_event_interval does fire."""
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=self._on_rise_callback,
      on_fall=self._on_fall_callback,
      min_event_interval=0.1,
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    # 60ms apart: the first fall (60ms after the rise) is suppressed, the
    # next below-threshold chunk (120ms after the rise) is not.
    chunks = [
      self._create_audio_chunk([2000]),  # rise at t0
      self._create_audio_chunk([1000]),  # t0+0.06: too soon
      self._create_audio_chunk([1000]),  # t0+0.12: fall fires
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock, step=0.06)
    
    assert len(self.rise_calls) == 1
    assert len(self.fall_calls) == 1
    assert self.fall_calls[0][1] - self.rise_calls[0][1] == pytest.approx(0.12)

  def test_debounce_suppresses_rise_soon_after_fall(self):
    """A rise inside min_event_interval of the last fall is suppressed.

    The rise edge is the one that sends the state machine into BACKUP, so
    it is pinned on its own: the 4th chunk of
    test_debouncing_prevents_rapid_events is ignored because the fall before
    it was, not because of the rise-side debounce.
    """
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=self._on_rise_callback,
      on_fall=self._on_fall_callback,
      min_event_interval=0.2,
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    chunks = [
      self._create_audio_chunk([2000]),  # t0+0.15: rise fires
      self._create_audio_chunk([1000]),  # t0+0.30: fall too soon
      self._create_audio_chunk([1000]),  # t0+0.45: fall fires
      self._create_audio_chunk([2000]),  # t0+0.60: rise too soon after fall
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock, step=0.15)
    
    assert len(self.rise_calls) == 1
    assert len(self.fall_calls) == 1
    assert monitor._above is False

  def test_event_timestamps_come_from_time_fn(self):
    """Callbacks get the injected clock's time, not the wall clock."""
    clock = FakeClock(start=500.0)
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=self._on_rise_callback,
      on_fall=self._on_fall_callback,
      min_event_interval=0.0,
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    chunks = [
      self._create_audio_chunk([2000]),  # rise at 501.0
      self._create_audio_chunk([1000]),  # fall at 502.0
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock, step=1.0)
    
    assert self.rise_calls == [(2000.0, 501.0)]
    assert self.fall_calls == [(1000.0, 502.0)]

  def test_last_chunk_age_uses_time_fn(self):
    """last_chunk_age_s() is None before any chunk, then reads the clock."""
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock)
    assert monitor.last_chunk_age_s() is None
    
    _run_to_completion(monitor, self.mock_mic, [self._create_audio_chunk([1000])], clock)
    assert monitor.last_chunk_age_s() == 0.0
    
    clock.advance(2.5)
    assert monitor.last_chunk_age_s() == pytest.approx(2.5)
    
    # Empty chunks are not "audio": they do not refresh the age
    _run_to_completion(monitor, self.mock_mic, [np.array([])], clock)
    assert monitor.last_chunk_age_s() == pytest.approx(2.51)
  
  def test_callback_exception_handling(self):
    """Test that callback exceptions don't crash the monitor."""
    def failing_callback(level, ts):
      raise Exception("Callback error")
    
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=1500.0,
      on_rise=failing_callback,
      on_fall=self._on_fall_callback,
      min_event_interval=0.0,
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    chunks = [
      self._create_audio_chunk([2000]),  # rise: callback raises
      self._create_audio_chunk([1000]),  # fall: still processed
    ]
    
    # Should not crash despite callback exception
    _run_to_completion(monitor, self.mock_mic, chunks, clock)
    
    # Monitor should still be functional: the rise edge was recorded and the
    # chunk after the failing callback was processed normally
    assert len(self.fall_calls) == 1
    assert monitor._above is False
    assert monitor.last_level() == 1000.0
  
  def test_is_above_state_tracking(self):
    """Test that is_above() correctly tracks threshold state."""
    monitor = AudioMonitor(threshold=1500.0)
    
    # Initially below threshold
    assert monitor.is_above() is False
    
    # The flag alone is not enough: with no capture thread running, a
    # frozen True must not read as metal (it used to, and the state machine
    # would loop into BACKUP on it forever).
    monitor._above = True
    assert monitor.is_above() is False
    
    # With a live thread the flag is reported as-is
    monitor._thread = threading.current_thread()
    assert monitor.is_above() is True
    
    # Simulate crossing below threshold
    monitor._above = False
    assert monitor.is_above() is False
  
  def test_last_level_tracking(self):
    """Test that last_level() returns the most recent computed level."""
    monitor = AudioMonitor(mode="peak")
    
    # Initially none
    assert monitor.last_level() == None
    
    # Simulate computing a level
    chunk = self._create_audio_chunk([2000])
    monitor._compute_level(chunk)
    assert monitor.last_level() == 2000.0
  
  def test_context_manager_interface(self):
    """Test the context manager interface (__enter__ and __exit__)."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    # Create a stream that keeps running until stop()
    first_read = threading.Event()
    self.mock_mic.stream.return_value = _blocking_stream(
      self._create_audio_chunk([1000]), monitor, first_read)
    
    with monitor as entered:
      assert entered is monitor
      assert first_read.wait(GUARD_S)
      assert monitor._thread is not None
      assert monitor._thread.is_alive()
      self.mock_mic.start.assert_called_once()
      thread = monitor._thread
    
    assert not thread.is_alive()
    assert monitor._thread is None
    
    # After context exit, should be cleaned up
    # Note: stop() is called twice - once in stop() method and once in _run() finally block
    assert self.mock_mic.stop.call_count >= 1
  
  def test_context_manager_exception_handling(self):
    """Test that context manager cleans up even when exceptions occur."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    # Create a stream that keeps running until stop()
    first_read = threading.Event()
    self.mock_mic.stream.return_value = _blocking_stream(
      self._create_audio_chunk([1000]), monitor, first_read)
    
    with pytest.raises(Exception, match="Test exception"):
      with monitor:
        assert first_read.wait(GUARD_S)
        assert monitor._thread is not None
        thread = monitor._thread
        raise Exception("Test exception")
    
    assert not thread.is_alive()
    assert monitor._thread is None
    
    # Should still be cleaned up despite exception
    # Note: stop() is called twice - once in stop() method and once in _run() finally block
    assert self.mock_mic.stop.call_count >= 1
  
  def test_empty_audio_chunks_handling(self):
    """Test handling of empty audio chunks."""
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock)
    
    # Create empty chunks around one valid chunk, 10ms apart
    chunks = [
      np.array([]),
      self._create_audio_chunk([1000]),  # One valid chunk
      np.array([]),
    ]
    
    _run_to_completion(monitor, self.mock_mic, chunks, clock, step=0.01)
    
    # Should handle empty chunks gracefully and process valid ones
    assert monitor._last_level == 1000.0
    # Only the valid chunk stamps the clock, not the empty one after it
    assert monitor._last_chunk_ts == pytest.approx(clock() - 0.01)
  
  def test_sleep_between_chunks(self):
    """Test that sleep_between_chunks parameter works correctly."""
    monitor = AudioMonitor(sleep_between_chunks=0.01, time_fn=FakeClock())
    
    chunks = [
      self._create_audio_chunk([1000]),
      np.array([]),  # empty chunks yield the CPU too
      self._create_audio_chunk([2000])
    ]
    
    # The sleep is patched out: assert it is asked for, never wait on it
    with patch('audio_monitor.time.sleep') as fake_sleep:
      _run_to_completion(monitor, self.mock_mic, chunks)
    
    # Should have slept the configured time once per chunk
    assert fake_sleep.call_args_list == [call(0.01)] * 3

  def test_zero_sleep_between_chunks_never_sleeps(self):
    """sleep_between_chunks=0 skips the sleep entirely."""
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=FakeClock())
    
    chunks = [self._create_audio_chunk([1000]), np.array([])]
    
    with patch('audio_monitor.time.sleep') as fake_sleep:
      _run_to_completion(monitor, self.mock_mic, chunks)
    
    fake_sleep.assert_not_called()
  
  def test_thread_stop_signal(self):
    """Test that the stop signal properly terminates the monitoring thread."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    
    # Run on a long-running stream until it has been read
    self._start_blocking(monitor)
    thread = monitor._thread
    
    monitor.stop()
    
    # Thread should be stopped
    assert monitor._thread is None
    assert not thread.is_alive()
  
  def test_microphone_stop_on_thread_exit(self):
    """Test that microphone is stopped when thread exits."""
    monitor = AudioMonitor(sleep_between_chunks=0)
    
    # Create a stream that ends quickly
    self.mock_mic.stream.return_value = iter([self._create_audio_chunk([1000])])
    
    monitor.start()
    # Let thread finish on its own; the join timeout is only a failure guard
    monitor._thread.join(GUARD_S)
    assert not monitor._thread.is_alive()
    
    # Microphone should be stopped by the thread itself, before any stop()
    self.mock_mic.stop.assert_called()
    assert monitor.is_alive() is False
    assert monitor._last_level == 1000.0
    
    monitor.stop()
  
  def test_parameter_type_conversion(self):
    """Test that parameters are properly converted to correct types."""
    monitor = AudioMonitor(
      channels="2",  # String that should be converted to int
      threshold="5000.0",  # String that should be converted to float
      min_event_interval="0.1",  # String that should be converted to float
      sleep_between_chunks="0.01"  # String that should be converted to float
    )
    
    assert isinstance(monitor.channels, int)
    assert isinstance(monitor.threshold, float)
    assert isinstance(monitor.min_event_interval, float)
    assert isinstance(monitor.sleep_between_chunks, float)
    
    assert monitor.channels == 2
    assert monitor.threshold == 5000.0
    assert monitor.min_event_interval == 0.1
    assert monitor.sleep_between_chunks == 0.01


  def test_capture_records_each_chunk_level_for_the_chart(self):
    """Every chunk's (timestamp, level) is queued for drain_levels(), the
    feed for the web UI's live audio chart."""
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock)
    chunks = [self._create_audio_chunk([100, -300]), self._create_audio_chunk([]),
              self._create_audio_chunk([2000])]

    _run_to_completion(monitor, self.mock_mic, chunks, clock=clock, step=0.01)

    # The empty chunk records nothing.
    assert monitor.drain_levels() == [(pytest.approx(1000.01), 300.0),
                                      (pytest.approx(1000.03), 2000.0)]
    assert monitor.drain_levels() == []

  def test_pending_levels_are_bounded_when_nothing_drains(self):
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock, max_pending_levels=3)
    chunks = [self._create_audio_chunk([level]) for level in (1, 2, 3, 4, 5)]

    _run_to_completion(monitor, self.mock_mic, chunks, clock=clock, step=0.01)

    assert [level for _, level in monitor.drain_levels()] == [3.0, 4.0, 5.0]

  def test_raw_chunks_are_kept_only_while_capture_is_on(self):
    """The Listen button's feed costs nothing until a browser asks for it."""
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=FakeClock())
    _run_to_completion(monitor, self.mock_mic, [self._create_audio_chunk([1, 2])])
    assert monitor.drain_raw_chunks() == []

    monitor.set_raw_capture(True)
    stereo = self._create_audio_chunk([5, -6, 7], channels=2)
    _run_to_completion(monitor, self.mock_mic,
                       [self._create_audio_chunk([1, -2]), self._create_audio_chunk([]), stereo])
    raw = monitor.drain_raw_chunks()
    # Empty chunks are skipped and stereo collapses to the first channel.
    assert [r.tolist() for r in raw] == [[1, -2], [5, -6, 7]]
    assert all(r.dtype == np.int16 and r.ndim == 1 for r in raw)
    assert monitor.drain_raw_chunks() == []

  def test_raw_chunks_are_copies(self):
    """The mic may reuse its buffer; a queued chunk must not change under us."""
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=FakeClock())
    monitor.set_raw_capture(True)
    chunk = self._create_audio_chunk([10, 20])
    _run_to_completion(monitor, self.mock_mic, [chunk])
    chunk[:] = 0
    assert monitor.drain_raw_chunks()[0].tolist() == [10, 20]

  def test_float_chunks_are_scaled_to_int16(self):
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=FakeClock())
    monitor.set_raw_capture(True)
    _run_to_completion(monitor, self.mock_mic, [np.array([0.5, -1.0, 2.0], dtype=np.float32)])
    assert monitor.drain_raw_chunks()[0].tolist() == [16383, -32767, 32767]

  def test_turning_capture_off_drops_the_backlog_and_bounds_it(self):
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=FakeClock(), max_pending_chunks=2)
    monitor.set_raw_capture(True)
    _run_to_completion(monitor, self.mock_mic,
                       [self._create_audio_chunk([v]) for v in (1, 2, 3)])
    assert [r.tolist() for r in monitor.drain_raw_chunks()] == [[2], [3]]
    _run_to_completion(monitor, self.mock_mic, [self._create_audio_chunk([4])])
    monitor.set_raw_capture(False)
    assert monitor.drain_raw_chunks() == []

  def test_start_records_the_mic_sample_rate(self):
    self.mock_mic.sample_rate = 16000
    monitor = AudioMonitor(sleep_between_chunks=0)
    with patch.object(threading.Thread, 'start'):
      monitor.start()
    assert monitor.sample_rate == 16000


  def test_each_chunk_feeds_the_spectrogram_and_the_clip_ring(self):
    """A tone comes out of drain_spectra() at its own frequency, and the raw
    samples are held for save_clip()."""
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock, fft_size=256,
                           clip_seconds=1.0)
    monitor.sample_rate = 8000  # what start() reads off the mic
    n = np.arange(600)
    tone = (10000 * np.sin(2 * np.pi * 1000 * n / 8000)).astype(np.int16)
    # 600-sample chunks over 256-sample frames: 2 frames, then 2 more once
    # the 88 carried samples meet the next chunk, so both chunks yield a row.
    _run_to_completion(monitor, self.mock_mic, [tone, tone], clock=clock, step=0.075)

    spectra = monitor.drain_spectra()
    assert [t for t, _ in spectra] == [pytest.approx(1000.075), pytest.approx(1000.15)]
    freqs = monitor.spectrum.frequencies()
    assert all(freqs[int(np.argmax(s))] == 1000.0 for _, s in spectra)
    assert monitor.drain_spectra() == []
    assert monitor.ring.snapshot().size == 1200
    assert monitor.spectrum_info() == {'sample_rate': 8000, 'fft_size': 256, 'bin_hz': 31.25}

  def test_beep_mode_scores_the_beep_and_not_loud_motor_noise(self):
    """The point of beep mode: a loud non-beep sound stays under a threshold
    a much quieter beep clears."""
    clock = FakeClock()
    rises = []
    monitor = AudioMonitor(mode="beep", threshold=7.0, sleep_between_chunks=0, time_fn=clock,
                           on_rise=lambda level, ts: rises.append(ts))
    t = np.arange(2000) / 16000
    motor = (12000 * np.sin(2 * np.pi * 1110 * t)).astype(np.int16)
    beep = sum(400 * np.sin(2 * np.pi * hz * t) for hz in (281, 1640, 2190, 2871, 3551,
                                                           4787, 5469, 6703, 7383))
    beep = (beep + np.random.default_rng(0).normal(0, 50, t.size)).astype(np.int16)

    _run_to_completion(monitor, self.mock_mic, [motor, motor, beep], clock=clock, step=0.125)

    levels = [level for _, level in monitor.drain_levels()]
    assert max(levels[:2]) < 3.0
    assert levels[2] > 20.0
    assert rises == [pytest.approx(1000.375)]
    assert monitor.drain_transitions() == [(pytest.approx(1000.375), True)]
    assert np.abs(motor).max() > 3 * np.abs(beep).max()  # motors far louder

  def _tone_chunks(self):
    """2000-sample chunks: the detector's high (coin) tone, and its low
    (iron) tone, which also lights the high tone's lines but more weakly -
    as on the 2026-12-09 recording, where it scored 20-60 dB on the beep."""
    t = np.arange(2000) / 16000
    noise = np.random.default_rng(0).normal(0, 50, t.size)
    high = sum(400 * np.sin(2 * np.pi * hz * t) for hz in BEEP_LINES_HZ)
    low = high / 4 + sum(1500 * np.sin(2 * np.pi * hz * t) for hz in FERROUS_LINES_HZ)
    return ((high + noise).astype(np.int16), (low + noise).astype(np.int16),
            noise.astype(np.int16))

  def _run_ferrous(self, chunks, **kwargs):
    """Run a reject_ferrous monitor over chunks; return (monitor, rise times)."""
    clock = FakeClock()
    rises = []
    monitor = AudioMonitor(mode="beep", threshold=7.0, reject_ferrous=True, sleep_between_chunks=0,
                           time_fn=clock, on_rise=lambda level, ts: rises.append(ts), **kwargs)
    _run_to_completion(monitor, self.mock_mic, list(chunks), clock=clock, step=0.125)
    return monitor, rises

  def test_reject_ferrous_rises_once_a_coin_sound_ends_and_holds_it(self):
    high, _, quiet = self._tone_chunks()
    monitor, rises = self._run_ferrous([quiet, high, high, high] + [quiet] * 12)

    assert len(rises) == 1
    assert rises[0] > 1000.5  # decided after the sound (1000.25-1000.5) ended
    (t_up, up), (t_down, down) = monitor.drain_transitions()
    assert (up, down) == (True, False)
    assert t_down - t_up >= 0.5  # held for the control loop to see

  def test_reject_ferrous_ignores_iron_and_marks_it(self):
    _, low, quiet = self._tone_chunks()
    monitor, rises = self._run_ferrous([low, low, low] + [quiet] * 4)
    assert rises == []
    assert monitor.drain_ferrous_hits() == [pytest.approx(1000.0, abs=0.13)]

  def test_a_coin_with_a_brief_low_edge_is_still_a_coin(self):
    """Driving over a coin on 2026-12-09: LLHHHHH, a short low grunt first."""
    high, low, quiet = self._tone_chunks()
    monitor, rises = self._run_ferrous([low, high, high] + [quiet] * 4)
    assert len(rises) == 1
    assert monitor.drain_ferrous_hits() == []

  def test_a_short_blip_is_ignored(self):
    high, _, quiet = self._tone_chunks()
    monitor, rises = self._run_ferrous([quiet, high] + [quiet] * 4)
    assert rises == []

  def test_high_tone_soon_after_iron_is_the_irons(self):
    """2026-12-09 22:22:22: iron's low tone, a short quiet, then 200 ms of
    high tone. Locked out by ferrous_lockout_s; with no lockout, it rises."""
    high, low, quiet = self._tone_chunks()
    chunks = [low, low, low] + [quiet] * 3 + [high, high, high] + [quiet] * 4
    assert self._run_ferrous(chunks, ferrous_lockout_s=1.0)[1] == []
    assert len(self._run_ferrous(chunks, ferrous_lockout_s=0.0)[1]) == 1

  def test_configure_tone_events_retunes_the_classifier(self):
    high, _, quiet = self._tone_chunks()
    chunks = [quiet, high, high, high] + [quiet] * 6
    monitor, rises = self._run_ferrous(chunks, coin_min_tone_s=2.0)
    assert rises == []  # 2 s of high tone needed; the sound had ~0.4 s
    monitor.configure_tone_events(margin_db=0.0, lockout_s=1.0, gap_s=0.25, coin_min_s=0.2,
                                  iron_min_s=0.2)
    assert monitor.tone_events.min_high_frames == 3  # 0.2 s of 64 ms frames
    assert monitor.tone_events.gap_frames == 4
    monitor.configure_tone_events(margin_db=2.0, lockout_s=0.6, gap_s=0.25, coin_min_s=0.2,
                                  iron_min_s=0.4)
    events = monitor.tone_events
    assert (events.lockout_s, events.margin_db, events.min_low_frames) == (0.6, 2.0, 6)

  def test_without_reject_ferrous_the_low_tone_counts(self):
    _, low, _ = self._tone_chunks()
    clock = FakeClock()
    rises = []
    monitor = AudioMonitor(mode="beep", threshold=7.0, min_chunks_above=2, sleep_between_chunks=0,
                           time_fn=clock, on_rise=lambda level, ts: rises.append(ts))
    _run_to_completion(monitor, self.mock_mic, [low, low], clock=clock, step=0.125)
    assert rises == [pytest.approx(1000.25)]
    assert monitor.drain_ferrous_hits() == []
    monitor.set_reject_ferrous(1)
    assert monitor.reject_ferrous is True

  def test_beep_mode_holds_the_level_until_a_frame_completes(self):
    monitor = AudioMonitor(mode="beep", sleep_between_chunks=0, fft_size=1024)
    monitor.spectrum = MagicMock(bin_hz=15.625)
    chunk = self._create_audio_chunk([1, 2, 3])
    assert monitor._compute_level(chunk, None) == 0.0
    monitor._last_level = 12.5
    assert monitor._compute_level(chunk, None) == 12.5

  def test_min_chunks_above_ignores_single_chunk_blips(self):
    """Scores shaped like the 2026-12-09 history: a 1-chunk blip, a coin
    holding 3 chunks, another 1-chunk blip. Only the coin rises."""
    clock = FakeClock()
    rises = []
    monitor = AudioMonitor(mode="peak", threshold=7.0, min_chunks_above=2, sleep_between_chunks=0,
                           time_fn=clock, on_rise=lambda level, ts: rises.append(level))
    levels = [1, 9, 0, 1, 28, 35, 30, 0, 1, 1, 17, 0, 1]
    chunks = [self._create_audio_chunk([v]) for v in levels]

    _run_to_completion(monitor, self.mock_mic, chunks, clock=clock, step=0.125)

    assert rises == [35.0]  # on the coin's second chunk
    assert [above for _, above in monitor.drain_transitions()] == [True, False]

  def test_min_chunks_above_defaults_to_rising_on_the_first_chunk(self):
    clock = FakeClock()
    rises = []
    monitor = AudioMonitor(mode="peak", threshold=7.0, sleep_between_chunks=0, time_fn=clock,
                           on_rise=lambda level, ts: rises.append(level))
    _run_to_completion(monitor, self.mock_mic, [self._create_audio_chunk([9])], clock=clock)
    assert rises == [9.0]
    monitor.set_min_chunks_above(0)
    assert monitor.min_chunks_above == 1

  def test_set_mode_restarts_the_level_history(self):
    monitor = AudioMonitor(mode="peak", time_fn=FakeClock())
    monitor._last_level, monitor._above = 9000.0, True
    monitor._levels.append((999.0, 12500.0))
    monitor.set_mode("peak")
    assert monitor._last_level == 9000.0  # same mode: untouched
    monitor.set_mode("beep")
    assert (monitor.mode, monitor._last_level, monitor._above) == ("beep", None, False)
    # The detection that was open is closed for the charts, and no
    # loudness reading is left queued for a dB chart.
    assert monitor.drain_transitions() == [(1000.0, False)]
    assert monitor.drain_levels() == []
    with pytest.raises(ValueError):
      monitor.set_mode("loud")

  def test_spectrum_info_before_any_audio_assumes_16k(self):
    monitor = AudioMonitor(fft_size=1024)
    assert monitor.spectrum_info() == {'sample_rate': 16000, 'fft_size': 1024,
                                       'bin_hz': 15.625}

  def test_spectrum_failure_never_stops_level_detection(self):
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock, threshold=1000)
    chunks = [self._create_audio_chunk([5000]), self._create_audio_chunk([6000])]

    with patch('audio_monitor.SpectrumAnalyzer', side_effect=ValueError("boom")):
      _run_to_completion(monitor, self.mock_mic, chunks, clock=clock, step=0.01)

    assert [level for _, level in monitor.drain_levels()] == [5000.0, 6000.0]
    assert monitor._above

  def test_save_clip_writes_the_ring_to_a_wav(self, tmp_path):
    clock = FakeClock()
    monitor = AudioMonitor(sleep_between_chunks=0, time_fn=clock)
    monitor.sample_rate = 8000
    with pytest.raises(RuntimeError):
      monitor.save_clip(str(tmp_path))  # nothing captured yet
    _run_to_completion(monitor, self.mock_mic,
                       [self._create_audio_chunk([7] * 4000)], clock=clock)

    path, seconds = monitor.save_clip(str(tmp_path), label="motors on")

    assert seconds == 0.5
    assert os.path.dirname(path) == str(tmp_path)
    assert path.endswith("-motors-on.wav")
    with wave.open(path) as wav:
      assert (wav.getframerate(), wav.getnframes()) == (8000, 4000)


class TestAudioMonitorIntegration:
  """Integration tests for AudioMonitor with more realistic scenarios."""
  
  def setup_method(self):
    """Set up test fixtures for integration tests."""
    self.mic_patcher = patch('audio_monitor.Microphone')
    self.mock_mic_class = self.mic_patcher.start()
    self.mock_mic = MagicMock()
    self.mock_mic_class.return_value = self.mock_mic
    
    self.rise_events = []
    self.fall_events = []
  
  def teardown_method(self):
    """Clean up after integration tests."""
    self.mic_patcher.stop()
  
  def _on_rise(self, level, timestamp):
    self.rise_events.append((level, timestamp))
  
  def _on_fall(self, level, timestamp):
    self.fall_events.append((level, timestamp))
  
  def test_realistic_audio_pattern(self):
    """Test with a realistic audio pattern (quiet -> loud -> quiet)."""
    # Create a realistic audio pattern
    quiet_chunk = np.array([500, 300, 400, 200], dtype=np.int16)  # Below threshold
    loud_chunk = np.array([8000, 12000, 10000, 15000], dtype=np.int16)  # Above threshold
    quiet_chunk2 = np.array([600, 400, 500, 300], dtype=np.int16)  # Below threshold again
    
    audio_chunks = [quiet_chunk, loud_chunk, quiet_chunk2]
    
    clock = FakeClock()
    monitor = AudioMonitor(
      threshold=5000.0,
      on_rise=self._on_rise,
      on_fall=self._on_fall,
      min_event_interval=0.0,
      sleep_between_chunks=0,
      time_fn=clock,
    )
    
    _run_to_completion(monitor, self.mock_mic, audio_chunks, clock)
    
    # Should detect one rise and one fall
    assert len(self.rise_events) == 1
    assert len(self.fall_events) == 1
    
    # Check that the levels are reasonable
    assert self.rise_events[0][0] > 5000.0  # Should be above threshold
    assert self.fall_events[0][0] < 5000.0  # Should be below threshold
  
  def test_smoothing_with_noisy_audio(self):
    """Test smoothing with noisy audio data."""
    # Create noisy audio with occasional spikes
    noisy_chunks = []
    for i in range(10):
      if i == 5:  # One spike
        chunk = np.array([20000], dtype=np.int16)
      else:
        chunk = np.array([1000 + np.random.randint(-500, 500)], dtype=np.int16)
      noisy_chunks.append(chunk)
    
    self.mock_mic.stream.return_value = iter(noisy_chunks)
    
    # Test without smoothing
    monitor_no_smooth = AudioMonitor(
      threshold=5000.0,
      mode="peak",
      smoothing_alpha=None
    )
    
    # Test with smoothing
    monitor_smooth = AudioMonitor(
      threshold=5000.0,
      mode="peak",
      smoothing_alpha=0.3
    )
    
    # Process same chunks with both monitors
    for chunk in noisy_chunks:
      monitor_no_smooth._compute_level(chunk)
      monitor_smooth._compute_level(chunk)
    
    # Smoothed version should be less spiky
    assert abs(monitor_smooth._last_level - 20000.0) < abs(monitor_no_smooth._last_level - 20000.0)
  
  def test_rms_vs_peak_comparison(self):
    """Test that RMS and peak modes give different results for the same audio."""
    # Create audio with varying amplitude
    chunk = np.array([1000, -2000, 500, -1500, 3000, -1000], dtype=np.int16)
    
    monitor_peak = AudioMonitor(mode="peak")
    monitor_rms = AudioMonitor(mode="rms")
    
    level_peak = monitor_peak._compute_level(chunk)
    level_rms = monitor_rms._compute_level(chunk)
    
    # Peak should be higher than RMS for this audio
    assert level_peak > level_rms
    assert level_peak == 3000.0  # max(abs(chunk))
    assert level_rms < 3000.0    # RMS should be lower


if __name__ == "__main__":
  pytest.main([__file__])
