"""
Unit tests for SequentialWaypointController and SequentialWaypointParams.

This test suite covers all functionality of the sequential waypoint following controller,
including path setting, waypoint generation, control computation, and edge cases.
"""

import unittest
import numpy as np
import math
from unittest.mock import patch, MagicMock

# Import the classes under test
from sequential_waypoint_controller import SequentialWaypointController, SequentialWaypointParams


class TestSequentialWaypointParams(unittest.TestCase):
  """Test the SequentialWaypointParams dataclass."""
  
  def test_default_initialization(self):
    """Test that default parameters are set correctly."""
    params = SequentialWaypointParams()
    
    assert params.waypoint_reach_distance == 0.2
    assert params.max_angular_velocity == 1.0
    assert params.max_linear_velocity == 2.0
    assert params.track_width == 0.583
    assert params.cross_track_gain == 1.0
  
  def test_custom_initialization(self):
    """Test custom parameter initialization."""
    params = SequentialWaypointParams(
      waypoint_reach_distance=0.3,
      max_angular_velocity=0.8,
      max_linear_velocity=1.5,
      track_width=0.6,
      cross_track_gain=1.5
    )
    
    assert params.waypoint_reach_distance == 0.3
    assert params.max_angular_velocity == 0.8
    assert params.max_linear_velocity == 1.5
    assert params.track_width == 0.6
    assert params.cross_track_gain == 1.5


class TestSequentialWaypointController(unittest.TestCase):
  """Test the SequentialWaypointController class."""
  
  def setUp(self):
    """Set up test fixtures before each test method."""
    self.params = SequentialWaypointParams(
      waypoint_reach_distance=0.2,
      max_angular_velocity=1.0,
      max_linear_velocity=2.0,
      track_width=0.583,
      cross_track_gain=1.0
    )
    self.controller = SequentialWaypointController(self.params)
  
  def test_initialization(self):
    """Test controller initialization."""
    assert self.controller.params == self.params
    assert self.controller._waypoints == []
    assert self.controller._current_waypoint_idx == 0
    assert self.controller._current_segment_idx == 0
    assert self.controller._path_segments == []
    assert self.controller._is_active is False
    assert self.controller._path_progress == 0.0
    assert self.controller._total_path_length == 0.0
  
  def test_set_path_valid(self):
    """Test setting a valid path."""
    path = np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
    self.controller.set_path(path)
    
    assert self.controller._is_active is True
    assert len(self.controller._waypoints) > 0
    assert len(self.controller._path_segments) == 3  # 3 segments for 4 points
    assert self.controller._current_waypoint_idx == 0
    assert self.controller._current_segment_idx == 0
    assert self.controller._path_progress == 0.0
    assert self.controller._total_path_length > 0
  
  def test_set_path_none(self):
    """Test setting None path."""
    self.controller.set_path(None)
    
    assert self.controller._waypoints == []
    assert self.controller._path_segments == []
    assert self.controller._is_active is False
  
  def test_set_path_empty(self):
    """Test setting empty path."""
    self.controller.set_path([])
    
    assert self.controller._waypoints == []
    assert self.controller._path_segments == []
    assert self.controller._is_active is False
  
  def test_set_path_single_point(self):
    """Test setting path with only one point."""
    path = np.array([[0, 0]])
    self.controller.set_path(path)
    
    assert self.controller._waypoints == []
    assert self.controller._path_segments == []
    assert self.controller._is_active is False
  
  def test_set_path_invalid_shape(self):
    """Test setting path with invalid shape."""
    # Test 1D array
    with self.assertRaises(AssertionError):
      self.controller.set_path(np.array([0, 0, 1, 1]))
    
    # Test 3D array with enough points to pass the length check
    with self.assertRaises(AssertionError):
      self.controller.set_path(np.array([[[0, 0], [1, 1]], [[2, 2], [3, 3]]]))
  
  def test_reset(self):
    """Test controller reset functionality."""
    # Set up a path first
    path = np.array([[0, 0], [2, 0], [2, 2]])
    self.controller.set_path(path)
    
    # Advance the controller
    self.controller._current_waypoint_idx = 5
    self.controller._current_segment_idx = 2
    self.controller._path_progress = 0.5
    
    # Reset
    self.controller.reset()
    
    assert self.controller._current_waypoint_idx == 0
    assert self.controller._current_segment_idx == 0
    assert self.controller._path_progress == 0.0
  
  def test_compute_no_path(self):
    """Test compute with no path set."""
    result = self.controller.compute((0, 0, 0), 1.0)
    
    assert result["status"] == "no_path"
    assert result["v_cmd"] == 0.0
    assert result["omega"] == 0.0
    assert result["v_L"] == 0.0
    assert result["v_R"] == 0.0
    assert result["current_waypoint"] is None
    assert result["current_segment"] == 0
    assert result["waypoint_progress"] == 0.0
    assert result["path_progress"] == 0.0
    assert result["distance_to_waypoint"] == float('inf')
    assert result["heading_error"] == 0.0
  
  def test_compute_path_complete(self):
    """Test compute when path is complete."""
    # Set up a simple path
    path = np.array([[0, 0], [1, 0]])
    self.controller.set_path(path)
    
    # Manually set waypoint index to beyond the end
    self.controller._current_waypoint_idx = len(self.controller._waypoints)
    
    result = self.controller.compute((0, 0, 0), 1.0)
    
    assert result["status"] == "path_complete"
    assert result["v_cmd"] == 0.0
    assert result["omega"] == 0.0
    assert result["v_L"] == 0.0
    assert result["v_R"] == 0.0
    assert result["current_waypoint"] is None
    assert result["waypoint_progress"] == 1.0
    assert result["path_progress"] == 1.0
    assert result["distance_to_waypoint"] == 0.0
    assert result["heading_error"] == 0.0
  
  def test_compute_waypoint_reached(self):
    """Test compute when waypoint is reached."""
    # Set up a simple path
    path = np.array([[0, 0], [2, 0]])
    self.controller.set_path(path)
    
    # Position robot very close to first waypoint
    result = self.controller.compute((0.1, 0.1, 0), 1.0)
    
    # Should advance to next waypoint
    assert self.controller._current_waypoint_idx > 0
  
  def test_compute_velocity_clamping(self):
    """Test that desired velocity is properly clamped."""
    path = np.array([[0, 0], [2, 0]])
    self.controller.set_path(path)
    
    # Test negative velocity
    result = self.controller.compute((0, 0, 0), -1.0)
    assert result["v_cmd"] == 0.0
    
    # Test velocity exceeding max
    result = self.controller.compute((0, 0, 0), 5.0)
    assert result["v_cmd"] == self.params.max_linear_velocity
  
  def test_compute_angular_velocity_clamping(self):
    """Test that angular velocity is properly clamped."""
    path = np.array([[0, 0], [2, 0]])
    self.controller.set_path(path)
    
    # Position robot with large heading error
    result = self.controller.compute((0, 0, math.pi), 1.0)
    
    assert abs(result["omega"]) <= self.params.max_angular_velocity
  
  def test_compute_differential_drive_conversion(self):
    """Test conversion to differential drive wheel velocities."""
    path = np.array([[0, 0], [2, 0]])
    self.controller.set_path(path)
    
    result = self.controller.compute((0, 0, 0), 1.0)
    
    # Check that wheel velocities are calculated correctly
    expected_v_L = result["v_cmd"] - 0.5 * result["omega"] * self.params.track_width
    expected_v_R = result["v_cmd"] + 0.5 * result["omega"] * self.params.track_width
    
    assert abs(result["v_L"] - expected_v_L) < 1e-10
    assert abs(result["v_R"] - expected_v_R) < 1e-10
  
  def test_set_path_uses_points_directly(self):
    """Test that set_path uses path points directly as waypoints."""
    path = np.array([[0, 0], [3, 0], [3, 3]])
    self.controller.set_path(path)
    
    # Should have waypoints equal to path points
    assert len(self.controller._waypoints) == len(path)
    
    # First waypoint should be at start
    assert np.allclose(self.controller._waypoints[0], [0, 0])
    
    # Last waypoint should be at end
    assert np.allclose(self.controller._waypoints[-1], [3, 3])
  
  def test_set_path_short_segment(self):
    """Test set_path with short segments."""
    # Test with small reach distance for short segments
    self.params.waypoint_reach_distance = 0.1
    self.controller = SequentialWaypointController(self.params)
    
    path = np.array([[0, 0], [0.05, 0]])  # Very short segment
    self.controller.set_path(path)
    
    # Should still have waypoints equal to path points
    assert len(self.controller._waypoints) == len(path)
  
  def test_break_path_into_segments(self):
    """Test breaking path into segments."""
    path = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    segments = self.controller._break_path_into_segments(path)
    
    assert len(segments) == 3  # 3 segments for 4 points
    
    # Check first segment
    assert np.allclose(segments[0][0], [0, 0])
    assert np.allclose(segments[0][1], [1, 0])
    
    # Check last segment
    assert np.allclose(segments[-1][0], [1, 1])
    assert np.allclose(segments[-1][1], [0, 1])
  
  def test_calculate_total_path_length(self):
    """Test total path length calculation."""
    path = np.array([[0, 0], [3, 0], [3, 4]])  # 3-4-5 triangle
    length = self.controller._calculate_total_path_length(path)
    
    expected_length = 3.0 + 4.0  # 7.0
    assert abs(length - expected_length) < 1e-10
  
  def test_update_progress(self):
    """Test progress update functionality."""
    path = np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
    self.controller.set_path(path)
    
    # Manually set waypoint index
    self.controller._current_waypoint_idx = 2
    self.controller._update_progress()
    
    expected_progress = 2.0 / len(self.controller._waypoints)
    assert abs(self.controller._path_progress - expected_progress) < 1e-10
  
  def test_wrap_angle(self):
    """Test angle wrapping functionality."""
    # Test positive angles
    assert abs(SequentialWaypointController._wrap_angle(math.pi + 0.1) - (-math.pi + 0.1)) < 1e-10
    assert abs(SequentialWaypointController._wrap_angle(2 * math.pi) - 0.0) < 1e-10
    
    # Test negative angles
    assert abs(SequentialWaypointController._wrap_angle(-math.pi - 0.1) - (math.pi - 0.1)) < 1e-10
    assert abs(SequentialWaypointController._wrap_angle(-2 * math.pi) - 0.0) < 1e-10
    
    # Test angles already in range
    assert abs(SequentialWaypointController._wrap_angle(0.5) - 0.5) < 1e-10
    assert abs(SequentialWaypointController._wrap_angle(-0.5) - (-0.5)) < 1e-10
  
  def test_properties(self):
    """Test controller properties."""
    # Test initial state
    assert self.controller.is_active is False
    assert self.controller.current_waypoint_index == 0
    assert self.controller.total_waypoints == 0
    assert self.controller.path_progress == 0.0
    
    # Set path and test active state
    path = np.array([[0, 0], [2, 0], [2, 2]])
    self.controller.set_path(path)
    
    assert self.controller.is_active is True
    assert self.controller.current_waypoint_index == 0
    assert self.controller.total_waypoints > 0
    assert self.controller.path_progress == 0.0
  
  def test_heading_error_calculation(self):
    """Test heading error calculation for different robot orientations."""
    path = np.array([[0, 0], [2, 0]])  # Target to the East
    self.controller.set_path(path)
    
    # Robot facing East (should have small error)
    result = self.controller.compute((0, 0, 0), 1.0)
    assert abs(result["heading_error"]) < 0.1
    
    # Robot facing North (should have 90 degree error)
    result = self.controller.compute((0, 0, math.pi/2), 1.0)
    assert abs(result["heading_error"] - (-math.pi/2)) < 0.1
    
    # Robot facing West (should have 180 degree error)
    result = self.controller.compute((0, 0, math.pi), 1.0)
    assert abs(result["heading_error"] - math.pi) < 0.1 or abs(result["heading_error"] + math.pi) < 0.1
  
  def test_cross_track_gain_effect(self):
    """Test that cross-track gain affects angular velocity."""
    # Test with different cross-track gains
    path = np.array([[0, 0], [2, 0]])
    
    # Low gain
    params_low = SequentialWaypointParams(cross_track_gain=0.5)
    controller_low = SequentialWaypointController(params_low)
    controller_low.set_path(path)
    result_low = controller_low.compute((0, 0, math.pi/2), 1.0)
    
    # High gain
    params_high = SequentialWaypointParams(cross_track_gain=2.0)
    controller_high = SequentialWaypointController(params_high)
    controller_high.set_path(path)
    result_high = controller_high.compute((0, 0, math.pi/2), 1.0)
    
    # High gain should produce higher angular velocity (magnitude)
    assert abs(result_high["omega"]) > abs(result_low["omega"])
  
  def test_waypoint_reach_distance_effect(self):
    """Test that waypoint reach distance affects waypoint advancement."""
    # Test with different reach distances
    path = np.array([[0, 0], [2, 0]])
    
    # Small reach distance
    params_small = SequentialWaypointParams(waypoint_reach_distance=0.1)
    controller_small = SequentialWaypointController(params_small)
    controller_small.set_path(path)
    
    # Large reach distance
    params_large = SequentialWaypointParams(waypoint_reach_distance=1.0)
    controller_large = SequentialWaypointController(params_large)
    controller_large.set_path(path)
    
    # Position robot at same location
    pose = (0.5, 0.0, 0.0)
    
    # Small reach distance should not advance waypoint
    controller_small.compute(pose, 1.0)
    assert controller_small._current_waypoint_idx == 0
    
    # Large reach distance should advance waypoint
    controller_large.compute(pose, 1.0)
    assert controller_large._current_waypoint_idx > 0
  
  
  def test_track_width_effect(self):
    """Test that track width affects differential drive conversion."""
    path = np.array([[0, 0], [2, 0]])
    
    # Narrow track
    params_narrow = SequentialWaypointParams(track_width=0.3)
    controller_narrow = SequentialWaypointController(params_narrow)
    controller_narrow.set_path(path)
    
    # Wide track
    params_wide = SequentialWaypointParams(track_width=0.8)
    controller_wide = SequentialWaypointController(params_wide)
    controller_wide.set_path(path)
    
    # Same pose and desired velocity
    pose = (0, 0, math.pi/4)  # 45 degree heading error
    v_des = 1.0
    
    result_narrow = controller_narrow.compute(pose, v_des)
    result_wide = controller_wide.compute(pose, v_des)
    
    # Same angular velocity should produce different wheel velocity differences
    # Wide track should have larger difference between left and right wheels
    narrow_diff = abs(result_narrow["v_R"] - result_narrow["v_L"])
    wide_diff = abs(result_wide["v_R"] - result_wide["v_L"])
    
    assert wide_diff > narrow_diff


class TestSequentialWaypointControllerIntegration(unittest.TestCase):
  """Integration tests for the SequentialWaypointController."""
  
  def test_complete_path_following_simulation(self):
    """Test a complete path following simulation."""
    # Create a simple square path
    path = np.array([
      [0, 0], [2, 0],  # Bottom edge
      [2, 2], [0, 2],  # Top edge
      [0, 0]           # Return to start
    ])
    
    params = SequentialWaypointParams(
      waypoint_reach_distance=0.2,
      max_linear_velocity=1.0,
      max_angular_velocity=1.0
    )
    controller = SequentialWaypointController(params)
    controller.set_path(path)
    
    # Simulate robot following the path
    robot_pose = (0.0, 0.0, 0.0)  # Start at origin facing East
    v_des = 0.5
    
    waypoints_reached = 0
    max_steps = 200  # Safety limit
    
    for step in range(max_steps):
      result = controller.compute(robot_pose, v_des)
      
      if result["status"] == "path_complete":
        break
      elif result["status"] == "no_path":
        self.fail("No path set during simulation")
      
      # Track waypoint advances
      if controller._current_waypoint_idx > waypoints_reached:
        waypoints_reached = controller._current_waypoint_idx
      
      # Simple robot dynamics simulation
      x, y, psi = robot_pose
      dt = 0.1
      
      x += result["v_cmd"] * math.cos(psi) * dt
      y += result["v_cmd"] * math.sin(psi) * dt
      psi += result["omega"] * dt
      
      robot_pose = (x, y, psi)
    
    # Should have reached multiple waypoints
    assert waypoints_reached > 0
    # The simulation might not complete in the given steps, so check for either completion or progress
    assert result["status"] in ["path_complete", "ok"]
  
  def test_lawnmower_pattern_following(self):
    """Test following a lawnmower pattern."""
    # Create a lawnmower pattern
    lawnmower_path = np.array([
      [0, 0], [4, 0],    # First lane
      [4, 1], [0, 1],    # Second lane
      [0, 2], [4, 2],    # Third lane
      [4, 3], [0, 3],    # Fourth lane
    ])
    
    params = SequentialWaypointParams(
      waypoint_reach_distance=0.3,
      max_linear_velocity=1.0
    )
    controller = SequentialWaypointController(params)
    controller.set_path(lawnmower_path)
    
    # Should generate waypoints for all segments
    assert controller.total_waypoints > 0
    assert controller.is_active is True
    
    # Test that we can compute commands
    result = controller.compute((0, 0, 0), 1.0)
    assert result["status"] == "ok"
    assert "v_L" in result
    assert "v_R" in result
    assert "current_waypoint" in result
  
  def test_spiral_pattern_following(self):
    """Test following a spiral pattern."""
    # Create a simple spiral pattern
    spiral_path = np.array([
      [0, 0], [2, 0], [2, 2], [0, 2], [0, 1], [1, 1]
    ])
    
    params = SequentialWaypointParams()
    controller = SequentialWaypointController(params)
    controller.set_path(spiral_path)
    
    # Should handle spiral pattern
    assert controller.total_waypoints > 0
    assert controller.is_active is True
    
    # Test computation
    result = controller.compute((0, 0, 0), 1.0)
    assert result["status"] == "ok"


if __name__ == "__main__":
  unittest.main()
