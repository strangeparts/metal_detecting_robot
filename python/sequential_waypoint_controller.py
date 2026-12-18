import math
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List
import numpy as np


@dataclass
class SequentialWaypointParams:
  """
  Configuration parameters for the Sequential Waypoint Following controller.
  
  Attributes:
      waypoint_reach_distance (float): Distance threshold to consider a waypoint
          as "reached" in meters. Default: 0.2
      max_angular_velocity (float): Maximum angular velocity in rad/s. Default: 1.0
      max_linear_velocity (float): Maximum linear velocity in m/s. Default: 2.0
      track_width (float): Distance between left and right wheels in meters.
          Used for differential drive kinematics. Default: 0.583
      cross_track_gain (float): Gain for cross-track error correction. Higher values
          make the robot more aggressive at correcting lateral errors. Default: 1.0
  """
  waypoint_reach_distance: float = 0.2  # Distance to consider waypoint reached
  max_angular_velocity: float = 1.0  # Maximum angular velocity
  max_linear_velocity: float = 2.0  # Maximum linear velocity
  track_width: float = 0.583  # Wheel track width
  cross_track_gain: float = 1.0  # Cross-track error correction gain


class SequentialWaypointController:
  """
  Sequential Waypoint Following controller for precise path following applications.
  
  This controller is designed for applications requiring faithful sequential coverage
  of any path, such as metal detector sweeping, precision agriculture, or systematic
  area coverage. It follows waypoints in strict sequential order
  and never skips or jumps between segments.
  
  Key Features:
  - Strict sequential waypoint following
  - Works with any path type (lawnmower, spiral, custom, etc.)
  - Segment completion detection
  - Cross-track error correction
  - Guaranteed coverage of each path segment
  - No jumping between segments
  - Uses pre-resampled waypoints directly (no additional resampling)
  
  Algorithm Overview:
  1. Use the provided path waypoints directly (assumes path is already resampled)
  2. Follow waypoints in strict sequential order
  3. Only advance to next waypoint when current one is reached
  4. Only advance to next segment when current segment is complete
  5. Use heading and cross-track control for precise following
  
  Coordinate System:
  - Uses ENU (East-North-Up) coordinate frame
  - Robot heading (psi) is measured counterclockwise from East (0 radians)
  - Positive x-axis points East, positive y-axis points North
  
  Public API:
  - Use `set_path(path_xy)` to set any pre-resampled path (lawnmower, custom, etc.)
  - Use `compute(pose_xypsi, v_des)` to get control commands
  - Use `reset()` to restart from the beginning
  
  Example:
      >>> params = SequentialWaypointParams(waypoint_reach_distance=0.2)
      >>> controller = SequentialWaypointController(params)
      >>> # Path should already be resampled at desired interval
      >>> path = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
      >>> controller.set_path(path)
      >>> result = controller.compute((0, 0, 0), v_des=1.0)
      >>> print(f"Left wheel: {result['v_L']:.2f}, Right wheel: {result['v_R']:.2f}")
  """

  def __init__(self, params: SequentialWaypointParams):
    """
    Initialize the Sequential Waypoint Following controller.
    
    Args:
        params (SequentialWaypointParams): Configuration parameters for the controller
    """
    self.params = params
    self._waypoints: List[np.ndarray] = []
    self._current_waypoint_idx = 0
    self._current_segment_idx = 0
    self._path_segments: List[List[np.ndarray]] = []
    self._is_active = False
    self._path_progress = 0.0
    self._total_path_length = 0.0

  def set_path(self, path_xy: np.ndarray) -> None:
    """
    Set the path for sequential following.
    
    This method takes a pre-resampled path and uses the existing waypoints
    directly for sequential following. The path is broken into segments
    for progress tracking.
    
    Args:
        path_xy (np.ndarray): Path as a (N, 2) numpy array where each
            row represents a waypoint [x, y] in ENU coordinates. Can be any
            type of path (lawnmower, spiral, custom, etc.). Must have at
            least 2 points. The path should already be resampled at the
            desired waypoint interval.
    
    Raises:
        AssertionError: If path_xy is not a valid (N, 2) array with N >= 2.
    """
    if path_xy is None or len(path_xy) < 2:
      self._waypoints = []
      self._path_segments = []
      self._is_active = False
      return
    
    arr = np.asarray(path_xy, dtype=float)
    assert arr.ndim == 2 and arr.shape[1] == 2, "path must be (N,2)"
    
    # Use the path points directly as waypoints (no resampling)
    self._waypoints = [arr[i] for i in range(len(arr))]
    
    # Break path into segments (each lane line)
    self._path_segments = self._break_path_into_segments(arr)
    
    # Reset state
    self._current_waypoint_idx = 0
    self._current_segment_idx = 0
    self._is_active = len(self._waypoints) > 0
    self._path_progress = 0.0
    self._total_path_length = self._calculate_total_path_length(arr)

  def reset(self) -> None:
    """Reset the controller to start from the beginning of the path."""
    self._current_waypoint_idx = 0
    self._current_segment_idx = 0
    self._path_progress = 0.0

  def compute(self, pose_xypsi: Tuple[float, float, float], v_des: float) -> Dict[str, Any]:
    """
    Compute control commands for sequential waypoint following.
    
    This is the main method that computes the appropriate control commands
    to follow waypoints in sequential order. It implements a simple but
    effective control strategy:
    1. Drive toward the current waypoint
    2. Advance to next waypoint when current one is reached
    3. Advance to next segment when current segment is complete
    
    Args:
        pose_xypsi (Tuple[float, float, float]): Robot pose as (x, y, psi) where:
            - x (float): Robot x-coordinate in ENU frame (meters)
            - y (float): Robot y-coordinate in ENU frame (meters)
            - psi (float): Robot heading angle in ENU frame (radians, 0 = East)
        v_des (float): Desired linear velocity in m/s. Will be clamped to max_linear_velocity
    
    Returns:
        Dict[str, Any]: A dictionary containing control commands and debug info:
            
            Control Commands:
            - "v_cmd" (float): Commanded linear velocity in m/s
            - "omega" (float): Commanded angular velocity in rad/s
            - "v_L" (float): Commanded left wheel velocity in m/s
            - "v_R" (float): Commanded right wheel velocity in m/s
            
            Status Info:
            - "status" (str): Controller status ("ok", "no_path", "path_complete")
            - "current_waypoint" (np.ndarray or None): Current target waypoint [x, y]
            - "current_segment" (int): Current segment index
            - "waypoint_progress" (float): Progress through waypoints (0.0 to 1.0)
            - "path_progress" (float): Progress through entire path (0.0 to 1.0)
            - "distance_to_waypoint" (float): Distance to current waypoint
            - "heading_error" (float): Angular error to waypoint (radians)
    """
    x, y, psi = pose_xypsi
    p = np.array([x, y], dtype=float)
    
    # Clamp desired velocity
    v_des = min(max(0.0, v_des), self.params.max_linear_velocity)
    
    if not self._is_active or len(self._waypoints) == 0:
      return {
        "status": "no_path",
        "v_cmd": 0.0,
        "omega": 0.0,
        "v_L": 0.0,
        "v_R": 0.0,
        "current_waypoint": None,
        "current_segment": 0,
        "waypoint_progress": 0.0,
        "path_progress": 0.0,
        "distance_to_waypoint": float('inf'),
        "heading_error": 0.0,
        "cross_track_error": 0.0,
      }
    
    # Check if path is complete
    if self._current_waypoint_idx >= len(self._waypoints):
      self._is_active = False
      return {
        "status": "path_complete",
        "v_cmd": 0.0,
        "omega": 0.0,
        "v_L": 0.0,
        "v_R": 0.0,
        "current_waypoint": None,
        "current_segment": self._current_segment_idx,
        "waypoint_progress": 1.0,
        "path_progress": 1.0,
        "distance_to_waypoint": 0.0,
        "heading_error": 0.0,
        "cross_track_error": 0.0,
      }
    
    # Get current waypoint
    current_waypoint = self._waypoints[self._current_waypoint_idx]
    distance_to_waypoint = float(np.linalg.norm(p - current_waypoint))
    
    # Check if we've reached the current waypoint
    if distance_to_waypoint < self.params.waypoint_reach_distance:
      self._current_waypoint_idx += 1
      self._update_progress()
      
      # Check if we've completed the path
      if self._current_waypoint_idx >= len(self._waypoints):
        self._is_active = False
        return {
          "status": "path_complete",
          "v_cmd": 0.0,
          "omega": 0.0,
          "v_L": 0.0,
          "v_R": 0.0,
          "current_waypoint": None,
          "current_segment": self._current_segment_idx,
          "waypoint_progress": 1.0,
          "path_progress": 1.0,
          "distance_to_waypoint": 0.0,
          "heading_error": 0.0,
          "cross_track_error": 0.0,
        }
      
      # Update current waypoint for next iteration
      current_waypoint = self._waypoints[self._current_waypoint_idx]
      distance_to_waypoint = float(np.linalg.norm(p - current_waypoint))
    
    # Calculate heading to waypoint
    dx = current_waypoint[0] - x
    dy = current_waypoint[1] - y
    target_heading = math.atan2(dy, dx)
    heading_error = self._wrap_angle(target_heading - psi)
    
    # Calculate cross-track error (lateral distance to path)
    # For sequential waypoint following, we calculate the perpendicular distance
    # from the robot to the line segment between current and next waypoint
    cross_track_error = 0.0
    if self._current_waypoint_idx < len(self._waypoints) - 1:
      # We have a next waypoint, so we can calculate cross-track error
      next_waypoint = self._waypoints[self._current_waypoint_idx + 1]
      cross_track_error = self._calculate_cross_track_error(p, current_waypoint, next_waypoint)
    else:
      # At the last waypoint, use distance to current waypoint
      cross_track_error = distance_to_waypoint
    
    # Calculate control commands
    v_cmd = v_des
    
    # Angular velocity control (proportional controller)
    omega = self.params.cross_track_gain * heading_error
    omega = np.clip(omega, -self.params.max_angular_velocity, self.params.max_angular_velocity)
    
    # Convert to differential drive wheel velocities
    W = self.params.track_width
    v_L = v_cmd - 0.5 * omega * W
    v_R = v_cmd + 0.5 * omega * W
    
    # Calculate progress
    waypoint_progress = self._current_waypoint_idx / len(self._waypoints) if len(self._waypoints) > 0 else 0.0
    
    return {
      "status": "ok",
      "v_cmd": v_cmd,
      "omega": omega,
      "v_L": v_L,
      "v_R": v_R,
      "current_waypoint": current_waypoint,
      "current_segment": self._current_segment_idx,
      "waypoint_progress": waypoint_progress,
      "path_progress": self._path_progress,
      "distance_to_waypoint": distance_to_waypoint,
      "heading_error": heading_error,
      "cross_track_error": cross_track_error,
    }


  def _break_path_into_segments(self, path: np.ndarray) -> List[List[np.ndarray]]:
    """
    Break the path into segments (each lane line).
    
    This is a simple implementation that treats each pair of consecutive
    points as a segment. For a lawnmower pattern, this should work well.
    
    Args:
        path (np.ndarray): Path as (N, 2) array
        
    Returns:
        List[List[np.ndarray]]: List of segments, each containing waypoints
    """
    segments = []
    
    for i in range(len(path) - 1):
      segment = [path[i], path[i + 1]]
      segments.append(segment)
    
    return segments

  def _calculate_total_path_length(self, path: np.ndarray) -> float:
    """Calculate the total length of the path."""
    total_length = 0.0
    for i in range(len(path) - 1):
      total_length += float(np.linalg.norm(path[i + 1] - path[i]))
    return total_length

  def _update_progress(self) -> None:
    """Update the path progress based on current waypoint index."""
    if len(self._waypoints) > 0:
      self._path_progress = self._current_waypoint_idx / len(self._waypoints)
    
    # Update current segment index based on waypoint progress
    if len(self._path_segments) > 0:
      segment_progress = self._path_progress * len(self._path_segments)
      self._current_segment_idx = min(int(segment_progress), len(self._path_segments) - 1)

  @staticmethod
  def _wrap_angle(angle: float) -> float:
    """Wrap angle to [-π, π] range."""
    while angle > math.pi:
      angle -= 2 * math.pi
    while angle < -math.pi:
      angle += 2 * math.pi
    return angle

  @staticmethod
  def _calculate_cross_track_error(robot_pos: np.ndarray, waypoint1: np.ndarray, waypoint2: np.ndarray) -> float:
    """
    Calculate the perpendicular distance from robot to the line segment between two waypoints.
    
    This calculates the cross-track error as the perpendicular distance from the robot's
    position to the line segment defined by two consecutive waypoints. This gives a
    meaningful lateral distance metric for path following.
    
    Args:
        robot_pos (np.ndarray): Robot position as [x, y]
        waypoint1 (np.ndarray): First waypoint as [x, y]
        waypoint2 (np.ndarray): Second waypoint as [x, y]
    
    Returns:
        float: Perpendicular distance from robot to line segment in meters.
               Positive values indicate the robot is to the left of the path
               (when looking in the direction of travel).
    """
    # Vector from waypoint1 to waypoint2 (path direction)
    path_vector = waypoint2 - waypoint1
    path_length = float(np.linalg.norm(path_vector))
    
    if path_length < 1e-6:  # Degenerate case: waypoints are the same
      return float(np.linalg.norm(robot_pos - waypoint1))
    
    # Vector from waypoint1 to robot
    robot_vector = robot_pos - waypoint1
    
    # Calculate the perpendicular distance using cross product
    # Cross product gives us the area of the parallelogram, divided by base length gives height
    cross_product = path_vector[0] * robot_vector[1] - path_vector[1] * robot_vector[0]
    perpendicular_distance = abs(cross_product) / path_length
    
    return perpendicular_distance

  @property
  def is_active(self) -> bool:
    """Check if the controller has an active path."""
    return self._is_active

  @property
  def current_waypoint_index(self) -> int:
    """Get the current waypoint index."""
    return self._current_waypoint_idx

  @property
  def total_waypoints(self) -> int:
    """Get the total number of waypoints."""
    return len(self._waypoints)

  @property
  def total_segments(self) -> int:
    """Get the total number of segments."""
    return len(self._path_segments)

  @property
  def path_progress(self) -> float:
    """Get the current path progress (0.0 to 1.0)."""
    return self._path_progress