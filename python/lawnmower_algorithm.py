from __future__ import annotations
from typing import List, Tuple, Optional
import math

# ----------------------------- Type aliases ----------------------------------

Point = Tuple[float, float]


class LawnmowerAlgorithm:
  """
  ENU-based lawnmower path generation

  This class generates a boustrophedon ("lawnmower") coverage path within a polygon
  defined in East-North-Up (ENU) coordinates.

  The class operates purely in ENU coordinates, making it simpler and more
  efficient for applications that already work in a local coordinate frame.

  Examples
  --------
  Create with polygon:
    >>> planner = LawnmowerAlgorithm([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)])
    >>> path_xy = planner.lawnmower(spacing=10.0, angle_deg=0.0)

  Create empty, set polygon later:
    >>> planner = LawnmowerAlgorithm()
    >>> planner.set_polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)])
    >>> path_xy = planner.lawnmower(spacing=10.0, angle_deg=90.0)
  """

  # ------------------------------ Lifecycle --------------------------------

  def __init__(self, polygon: Optional[List[Point]] = None):
    """
    Initialize the planner with optional ENU polygon.

    Parameters
    ----------
    polygon : Optional[List[Point]]
      Optional polygon vertices as (x, y) in ENU coordinates. May be omitted and set later.
    """
    self.polygon: List[Point] = []

    if polygon:
      self.set_polygon(polygon)

  # ------------------------------ Public API --------------------------------

  def set_polygon(self, polygon: List[Point]) -> None:
    """
    Replace polygon with new ENU vertices.

    Parameters
    ----------
    polygon : List[Point]
      Polygon vertices as (x, y) in ENU coordinates.

    Raises
    ------
    ValueError
      If polygon has fewer than 3 vertices.
    """
    if len(polygon) < 3:
      raise ValueError("Polygon needs at least 3 vertices")
    self.polygon = polygon[:]

  def add_vertex(self, x: float, y: float) -> None:
    """
    Add one vertex (x, y) to the polygon being built.

    Parameters
    ----------
    x, y : float
      ENU coordinates of the vertex to add.
    """
    self.polygon.append((float(x), float(y)))

  def clear_polygon(self) -> None:
    """
    Remove all polygon vertices.
    """
    self.polygon = []

  def lawnmower(
      self,
      spacing: float,
      angle_deg: float = 0.0,
      start_offset: Optional[float] = None,
      origin: Optional[Point] = None,
  ) -> List[Point]:
    """
    Generate a boustrophedon (lawnmower) path within the current ENU polygon.

    This method implements a scanline-based coverage algorithm that creates parallel
    stripes across the polygon, alternating direction (left-to-right, right-to-left)
    to minimize travel time between stripes.

    Algorithm Overview:
    1. Rotate polygon to align stripes with coordinate axes
    2. Generate scanlines at regular intervals across the polygon
    3. Find intersections between scanlines and polygon edges
    4. Create alternating stripes (boustrophedon pattern)
    5. Connect stripes with minimal travel paths
    6. Rotate result back to original orientation

    Parameters
    ----------
    spacing : float
      Distance between adjacent stripes (meters), must be > 0.
    angle_deg : float
      Sweep orientation in degrees. 0° => stripes run along +x.
    start_offset : Optional[float]
      Optional offset from min sweep coord to first line; defaults to spacing/2.
    origin : Optional[Point]
      Rotation origin (x, y); defaults to the polygon centroid.

    Returns
    -------
    List[Point]
      Ordered path points (x, y) in meters (ENU).

    Raises
    ------
    ValueError
      If spacing <= 0 or no polygon has been defined (≥3 vertices).
    """
    # Input validation
    if spacing <= 0:
      raise ValueError("spacing must be > 0")
    
    if len(self.polygon) < 3:
      raise ValueError("No polygon defined yet. Add at least 3 vertices.")

    # Ensure polygon is closed (first and last points are the same)
    poly = self._close_polygon(self.polygon)
    
    # Use polygon centroid as rotation origin if not specified
    if origin is None:
      origin = LawnmowerAlgorithm._polygon_centroid(poly)

    # Convert angle to radians and prepare for rotation
    angle_rad = math.radians(angle_deg)
    rot = -angle_rad  # Negative rotation to align stripes with axes
    
    # Rotate polygon so stripes can be generated along coordinate axes
    # This simplifies the scanline intersection calculations
    poly_r = LawnmowerAlgorithm._rotate_many(poly, rot, origin)

    # Find the bounding box of the rotated polygon to determine scanline range
    ys = [p[1] for p in poly_r[:-1]]  # Exclude last point (duplicate of first)
    ymin, ymax = min(ys), max(ys)
    
    # Set default start offset if not provided
    if start_offset is None:
      start_offset = spacing / 2.0

    # Generate scanline y-coordinates at regular intervals
    eps = 1e-9  # Small epsilon for floating-point comparisons
    y_values: List[float] = []
    y = ymin + start_offset
    while y <= ymax - eps:  # Include the top boundary
      y_values.append(y)
      y += spacing

    # Build the lawnmower path in rotated coordinates
    path_r: List[Point] = []
    go_ltr = True  # Direction flag: True = left-to-right, False = right-to-left
    prev_end: Optional[Point] = None  # End point of previous stripe

    # Process each scanline to create alternating stripes
    for y in y_values:
      # Find all x-coordinates where the scanline intersects polygon edges
      xs = LawnmowerAlgorithm._scanline_intersections(poly_r, y, eps=1e-12)
      
      # Group intersection points into line segments within the polygon
      segs = LawnmowerAlgorithm._pairwise_segments(xs)
      if not segs:
        continue  # Skip if no valid segments found

      # Create points for this stripe, alternating direction
      stripe_pts: List[Point] = []
      for (x0, x1) in segs:
        if go_ltr:
          # Left-to-right: start at x0, end at x1
          stripe_pts.extend([(x0, y), (x1, y)])
        else:
          # Right-to-left: start at x1, end at x0
          stripe_pts.extend([(x1, y), (x0, y)])

      # Connect to previous stripe with direct diagonal path
      # This is more efficient than the 2-hop connector
      if prev_end is not None:
        start_pt = stripe_pts[0]
        
        # Add direct diagonal connection from previous end to current start
        # This creates a single diagonal segment instead of horizontal+vertical hops
        if prev_end != start_pt:
          path_r.append(start_pt)
        
        # Add the stripe points to the path (excluding the first point since it's already added)
        path_r.extend(stripe_pts[1:])
      else:
        # First stripe - add all points
        path_r.extend(stripe_pts)
      prev_end = stripe_pts[-1]  # Remember end point for next connection
      go_ltr = not go_ltr  # Alternate direction for next stripe

    # Rotate the complete path back to original orientation
    return LawnmowerAlgorithm._rotate_many(path_r, angle_rad, origin)

  @staticmethod
  def resample_polyline(points: List[Point], interval: float) -> List[Point]:
    """
    Resample a polyline to ~uniform spacing (keeps first/last points).

    Parameters
    ----------
    points : List[Point]
      Input polyline vertices (x, y).
    interval : float
      Desired step length (m) between consecutive output points.

    Returns
    -------
    List[Point]
      Resampled points. If `interval <= 0` or the polyline is too short,
      the input list is returned unchanged.
    """
    if interval <= 0.0 or len(points) < 2:
      return points[:]

    out = [points[0]]
    acc = 0.0
    for i in range(1, len(points)):
      x0, y0 = points[i - 1]
      x1, y1 = points[i]
      seg_len = math.hypot(x1 - x0, y1 - y0)
      if seg_len == 0.0:
        continue
      ux = (x1 - x0) / seg_len
      uy = (y1 - y0) / seg_len
      while acc + seg_len >= interval:
        need = interval - acc
        # Advance from the current on-segment anchor (x0, y0), NOT from
        # out[-1] — at the start of a new segment out[-1] can still be on
        # the previous segment (carried as `acc` leftover distance), and
        # stepping from there in the new segment's direction cuts the corner.
        nx = x0 + ux * need
        ny = y0 + uy * need
        out.append((nx, ny))
        seg_len -= need
        x0, y0 = nx, ny
        acc = 0.0
      acc += seg_len
    if out[-1] != points[-1]:
      out.append(points[-1])
    return out

  @staticmethod
  def headings(points: List[Point]) -> List[float]:
    """
    Compute per-point headings (radians) along a polyline.

    Returns
    -------
    List[float]
      Heading at each input point (last point reuses previous segment angle).
    """
    if len(points) < 2:
      return [0.0 for _ in points]
    hs: List[float] = []
    for i in range(len(points) - 1):
      dx = points[i + 1][0] - points[i][0]
      dy = points[i + 1][1] - points[i][1]
      hs.append(math.atan2(dy, dx))
    hs.append(hs[-1])
    return hs

  @staticmethod
  def tuples_to_lists(coords: List[Tuple[float, float]]) -> List[List[float]]:
    """
    Convert a list of tuples [(a, b), ...] into a list of lists [[a, b], ...].

    This is often useful when emitting JSON to web front-ends that expect lists.
    """
    return [list(t) for t in coords]

  # ----------------------------- Private utils ------------------------------

  @staticmethod
  def _rotate(p: Point, angle_rad: float, origin: Point = (0.0, 0.0)) -> Point:
    ox, oy = origin
    x, y = p[0] - ox, p[1] - oy
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (ox + c * x - s * y, oy + s * x + c * y)

  @classmethod
  def _rotate_many(cls, pts: List[Point], angle_rad: float, origin: Point = (0.0, 0.0)) -> List[Point]:
    return [cls._rotate(p, angle_rad, origin) for p in pts]

  @staticmethod
  def _close_polygon(poly: List[Point]) -> List[Point]:
    if len(poly) < 3:
      raise ValueError("Polygon needs at least 3 points.")
    return poly if poly[0] == poly[-1] else poly + [poly[0]]

  @staticmethod
  def _scanline_intersections(poly: List[Point], y: float, eps: float = 1e-12) -> List[float]:
    xs: List[float] = []
    n = len(poly) - 1
    for i in range(n):
      (x1, y1) = poly[i]
      (x2, y2) = poly[i + 1]
      if abs(y2 - y1) < eps:
        continue
      ymin = min(y1, y2)
      ymax = max(y1, y2)
      if y + eps < ymin or y >= ymax - eps:
        continue
      t = (y - y1) / (y2 - y1)
      xs.append(x1 + t * (x2 - x1))
    xs.sort()
    return xs

  @staticmethod
  def _pairwise_segments(xs: List[float]) -> List[Tuple[float, float]]:
    if len(xs) % 2 != 0:
      xs = xs[:-1]
    return [(xs[i], xs[i + 1]) for i in range(0, len(xs), 2)]

  @staticmethod
  def _polygon_centroid(poly: List[Point]) -> Point:
    area_acc = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    n = len(poly) - 1
    for i in range(n):
      (x1, y1) = poly[i]
      (x2, y2) = poly[i + 1]
      cross = x1 * y2 - x2 * y1
      area_acc += cross
      cx_acc += (x1 + x2) * cross
      cy_acc += (y1 + y2) * cross
    if abs(area_acc) < 1e-12:
      xs = [p[0] for p in poly[:-1]]
      ys = [p[1] for p in poly[:-1]]
      return (sum(xs) / len(xs), sum(ys) / len(ys))
    area = area_acc / 2.0
    return (cx_acc / (6.0 * area), cy_acc / (6.0 * area))