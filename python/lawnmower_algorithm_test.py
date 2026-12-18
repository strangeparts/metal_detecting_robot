import unittest
from typing import List, Tuple
from lawnmower_algorithm import LawnmowerAlgorithm, Point


class TestLawnmowerAlgorithm(unittest.TestCase):
  """Unit tests for the LawnmowerAlgorithm class."""

  def setUp(self):
    """Set up test fixtures before each test method."""
    # Simple rectangular polygon for testing
    self.rect_polygon = [
      (0.0, 0.0),    # Bottom-left
      (100.0, 0.0),  # Bottom-right
      (100.0, 50.0), # Top-right
      (0.0, 50.0)    # Top-left
    ]
    
    # Triangle polygon for testing
    self.triangle_polygon = [
      (0.0, 0.0),
      (50.0, 0.0),
      (25.0, 50.0)
    ]

  def test_init_without_polygon(self):
    """Test initialization without providing a polygon."""
    planner = LawnmowerAlgorithm()
    self.assertEqual(len(planner.polygon), 0)
    self.assertIsInstance(planner.polygon, list)

  def test_init_with_polygon(self):
    """Test initialization with a polygon."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    self.assertEqual(len(planner.polygon), 4)
    self.assertEqual(planner.polygon, self.rect_polygon)

  def test_init_with_invalid_polygon(self):
    """Test initialization with invalid polygon (too few vertices)."""
    invalid_polygon = [(0.0, 0.0), (10.0, 0.0)]  # Only 2 vertices
    with self.assertRaises(ValueError) as context:
      LawnmowerAlgorithm(invalid_polygon)
    self.assertIn("Polygon needs at least 3 vertices", str(context.exception))

  def test_set_polygon_valid(self):
    """Test setting a valid polygon."""
    planner = LawnmowerAlgorithm()
    planner.set_polygon(self.rect_polygon)
    self.assertEqual(planner.polygon, self.rect_polygon)

  def test_set_polygon_invalid(self):
    """Test setting an invalid polygon (too few vertices)."""
    planner = LawnmowerAlgorithm()
    invalid_polygon = [(0.0, 0.0), (10.0, 0.0)]  # Only 2 vertices
    with self.assertRaises(ValueError) as context:
      planner.set_polygon(invalid_polygon)
    self.assertIn("Polygon needs at least 3 vertices", str(context.exception))

  def test_set_polygon_creates_copy(self):
    """Test that set_polygon creates a copy of the input polygon."""
    planner = LawnmowerAlgorithm()
    original_polygon = self.rect_polygon[:]  # Make a copy
    planner.set_polygon(original_polygon)
    
    # Modify original polygon
    original_polygon.append((200.0, 200.0))
    
    # Planner's polygon should be unchanged
    self.assertEqual(len(planner.polygon), 4)
    self.assertNotEqual(planner.polygon, original_polygon)

  def test_add_vertex(self):
    """Test adding vertices to the polygon."""
    planner = LawnmowerAlgorithm()
    
    # Add vertices one by one
    planner.add_vertex(0.0, 0.0)
    planner.add_vertex(10.0, 0.0)
    planner.add_vertex(10.0, 10.0)
    planner.add_vertex(0.0, 10.0)
    
    expected_polygon = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    self.assertEqual(planner.polygon, expected_polygon)

  def test_add_vertex_converts_to_float(self):
    """Test that add_vertex converts inputs to float."""
    planner = LawnmowerAlgorithm()
    planner.add_vertex(5, 10)  # Integers
    planner.add_vertex("15.5", "20.5")  # Strings
    
    expected_polygon = [(5.0, 10.0), (15.5, 20.5)]
    self.assertEqual(planner.polygon, expected_polygon)

  def test_clear_polygon(self):
    """Test clearing the polygon."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    self.assertEqual(len(planner.polygon), 4)
    
    planner.clear_polygon()
    self.assertEqual(len(planner.polygon), 0)

  def test_lawnmower_basic(self):
    """Test basic lawnmower path generation."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    path = planner.lawnmower(spacing=10.0, angle_deg=0.0)
    
    # Should return a list of points
    self.assertIsInstance(path, list)
    self.assertGreater(len(path), 0)
    
    # All points should be tuples of floats
    self.assertIsInstance(path[0], tuple)
    self.assertEqual(len(path[0]), 2)
    self.assertIsInstance(path[0][0], float)
    self.assertIsInstance(path[0][1], float)

  def test_lawnmower_invalid_spacing(self):
    """Test lawnmower with invalid spacing."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    
    with self.assertRaises(ValueError) as context:
      planner.lawnmower(spacing=0.0, angle_deg=0.0)
    self.assertIn("spacing must be > 0", str(context.exception))
    
    with self.assertRaises(ValueError) as context:
      planner.lawnmower(spacing=-5.0, angle_deg=0.0)
    self.assertIn("spacing must be > 0", str(context.exception))

  def test_lawnmower_no_polygon(self):
    """Test lawnmower without a polygon defined."""
    planner = LawnmowerAlgorithm()  # No polygon set
    
    with self.assertRaises(ValueError) as context:
      planner.lawnmower(spacing=10.0, angle_deg=0.0)
    self.assertIn("No polygon defined yet", str(context.exception))

  def test_lawnmower_different_angles(self):
    """Test lawnmower with different sweep angles."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    
    # Test 0 degrees (horizontal stripes)
    path_0 = planner.lawnmower(spacing=10.0, angle_deg=0.0)
    self.assertGreater(len(path_0), 0)
    
    # Test 90 degrees (vertical stripes)
    path_90 = planner.lawnmower(spacing=10.0, angle_deg=90.0)
    self.assertGreater(len(path_90), 0)
    
    # Test 45 degrees (diagonal stripes)
    path_45 = planner.lawnmower(spacing=10.0, angle_deg=45.0)
    self.assertGreater(len(path_45), 0)

  def test_lawnmower_custom_origin(self):
    """Test lawnmower with custom rotation origin."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    custom_origin = (50.0, 25.0)
    
    path = planner.lawnmower(spacing=10.0, angle_deg=0.0, origin=custom_origin)
    self.assertGreater(len(path), 0)

  def test_lawnmower_custom_start_offset(self):
    """Test lawnmower with custom start offset."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    
    path = planner.lawnmower(spacing=10.0, angle_deg=0.0, start_offset=5.0)
    self.assertGreater(len(path), 0)

  def test_resample_polyline_basic(self):
    """Test basic polyline resampling."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)]
    
    resampled = LawnmowerAlgorithm.resample_polyline(points, interval=5.0)
    
    # Should return a list of points
    self.assertIsInstance(resampled, list)
    self.assertGreaterEqual(len(resampled), len(points))
    
    # First and last points should be preserved
    self.assertEqual(resampled[0], points[0])
    self.assertEqual(resampled[-1], points[-1])

  def test_resample_polyline_invalid_interval(self):
    """Test resample_polyline with invalid interval."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
    
    # Zero interval should return original points
    result = LawnmowerAlgorithm.resample_polyline(points, interval=0.0)
    self.assertEqual(result, points)
    
    # Negative interval should return original points
    result = LawnmowerAlgorithm.resample_polyline(points, interval=-5.0)
    self.assertEqual(result, points)

  def test_resample_polyline_short_polyline(self):
    """Test resample_polyline with short polyline."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0)]  # Only one point
    
    result = LawnmowerAlgorithm.resample_polyline(points, interval=5.0)
    self.assertEqual(result, points)

  def test_resample_polyline_empty_polyline(self):
    """Test resample_polyline with empty polyline."""
    planner = LawnmowerAlgorithm()
    points = []

    result = LawnmowerAlgorithm.resample_polyline(points, interval=5.0)
    self.assertEqual(result, points)

  def test_resample_polyline_corner_case(self):
    """Regression test for corner-cutting across polyline segments.

    Before the fix, the next output point across a corner was computed
    as ``out[-1] + new_direction * need`` - stepping from an off-segment
    anchor in the new segment's direction. That pulls the path inward
    at every corner. After the fix, each resampled point must lie on
    one of the two input segments.
    """
    points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    resampled = LawnmowerAlgorithm.resample_polyline(points, interval=3.0)

    # First/last preserved.
    self.assertEqual(resampled[0], (0.0, 0.0))
    self.assertEqual(resampled[-1], (10.0, 10.0))

    # Every resampled point lies on one of the two segments.
    EPS = 1e-9
    for (x, y) in resampled:
      on_bottom = abs(y) < EPS and -EPS <= x <= 10.0 + EPS
      on_right = abs(x - 10.0) < EPS and -EPS <= y <= 10.0 + EPS
      self.assertTrue(on_bottom or on_right, f"Point ({x}, {y}) is off both segments")

    # Specifically, the point at arc-length 12 (i.e., 2 m past the corner)
    # must be exactly (10, 2). The pre-fix code produced (9, 2).
    expected = (10.0, 2.0)
    self.assertTrue(
      any(abs(x - expected[0]) < EPS and abs(y - expected[1]) < EPS for (x, y) in resampled),
      f"Expected waypoint {expected} not found; got {resampled}",
    )

  def test_headings_basic(self):
    """Test basic heading calculation."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    
    headings = LawnmowerAlgorithm.headings(points)
    
    # Should return list of floats
    self.assertIsInstance(headings, list)
    self.assertEqual(len(headings), len(points))
    
    # All headings should be floats
    for heading in headings:
      self.assertIsInstance(heading, float)

  def test_headings_single_point(self):
    """Test headings with single point."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0)]
    
    headings = LawnmowerAlgorithm.headings(points)
    self.assertEqual(headings, [0.0])

  def test_headings_empty_list(self):
    """Test headings with empty list."""
    planner = LawnmowerAlgorithm()
    points = []
    
    headings = LawnmowerAlgorithm.headings(points)
    self.assertEqual(headings, [])

  def test_headings_horizontal_line(self):
    """Test headings for horizontal line (should be 0 radians)."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (10.0, 0.0)]
    
    headings = LawnmowerAlgorithm.headings(points)
    self.assertAlmostEqual(headings[0], 0.0, places=10)
    self.assertAlmostEqual(headings[1], 0.0, places=10)

  def test_headings_vertical_line(self):
    """Test headings for vertical line (should be π/2 radians)."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (0.0, 10.0)]
    
    headings = LawnmowerAlgorithm.headings(points)
    self.assertAlmostEqual(headings[0], 1.5707963267948966, places=10)
    self.assertAlmostEqual(headings[1], 1.5707963267948966, places=10)

  def test_tuples_to_lists(self):
    """Test conversion of tuples to lists."""
    planner = LawnmowerAlgorithm()
    tuples = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    
    lists = LawnmowerAlgorithm.tuples_to_lists(tuples)
    
    expected = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    self.assertEqual(lists, expected)

  def test_tuples_to_lists_empty(self):
    """Test tuples_to_lists with empty list."""
    planner = LawnmowerAlgorithm()
    result = LawnmowerAlgorithm.tuples_to_lists([])
    self.assertEqual(result, [])

  # Tests for private methods (using class methods to access them)

  def test_rotate_single_point(self):
    """Test rotation of a single point."""
    point = (10.0, 0.0)
    rotated = LawnmowerAlgorithm._rotate(point, 1.5707963267948966, (0.0, 0.0))
    
    # 90-degree rotation of (10, 0) should give (0, 10)
    self.assertAlmostEqual(rotated[0], 0.0, places=10)
    self.assertAlmostEqual(rotated[1], 10.0, places=10)

  def test_rotate_with_origin(self):
    """Test rotation around a custom origin."""
    point = (10.0, 0.0)
    origin = (5.0, 0.0)
    rotated = LawnmowerAlgorithm._rotate(point, 1.5707963267948966, origin)
    
    # Should rotate around the origin
    self.assertAlmostEqual(rotated[0], 5.0, places=10)
    self.assertAlmostEqual(rotated[1], 5.0, places=10)

  def test_rotate_many(self):
    """Test rotation of multiple points."""
    points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    rotated = LawnmowerAlgorithm._rotate_many(points, 1.5707963267948966, (0.0, 0.0))
    
    self.assertEqual(len(rotated), len(points))
    # First point should remain at origin
    self.assertAlmostEqual(rotated[0][0], 0.0, places=10)
    self.assertAlmostEqual(rotated[0][1], 0.0, places=10)

  def test_close_polygon_already_closed(self):
    """Test _close_polygon with already closed polygon."""
    closed_polygon = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    result = LawnmowerAlgorithm._close_polygon(closed_polygon)
    self.assertEqual(result, closed_polygon)

  def test_close_polygon_not_closed(self):
    """Test _close_polygon with open polygon."""
    open_polygon = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    result = LawnmowerAlgorithm._close_polygon(open_polygon)
    expected = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    self.assertEqual(result, expected)

  def test_close_polygon_invalid(self):
    """Test _close_polygon with invalid polygon."""
    with self.assertRaises(ValueError) as context:
      LawnmowerAlgorithm._close_polygon([(0.0, 0.0), (10.0, 0.0)])
    self.assertIn("Polygon needs at least 3 points", str(context.exception))

  def test_scanline_intersections(self):
    """Test scanline intersection calculation."""
    # Simple rectangle polygon
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    
    # Horizontal line at y=5 should intersect at x=0 and x=10
    intersections = LawnmowerAlgorithm._scanline_intersections(poly, 5.0)
    self.assertEqual(len(intersections), 2)
    self.assertAlmostEqual(intersections[0], 0.0, places=10)
    self.assertAlmostEqual(intersections[1], 10.0, places=10)

  def test_scanline_intersections_no_intersection(self):
    """Test scanline intersection with no intersections."""
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    
    # Line at y=15 should not intersect
    intersections = LawnmowerAlgorithm._scanline_intersections(poly, 15.0)
    self.assertEqual(len(intersections), 0)

  def test_pairwise_segments_even_count(self):
    """Test _pairwise_segments with even number of intersections."""
    xs = [0.0, 5.0, 10.0, 15.0]
    segments = LawnmowerAlgorithm._pairwise_segments(xs)
    expected = [(0.0, 5.0), (10.0, 15.0)]
    self.assertEqual(segments, expected)

  def test_pairwise_segments_odd_count(self):
    """Test _pairwise_segments with odd number of intersections."""
    xs = [0.0, 5.0, 10.0, 15.0, 20.0]
    segments = LawnmowerAlgorithm._pairwise_segments(xs)
    expected = [(0.0, 5.0), (10.0, 15.0)]  # Last point should be dropped
    self.assertEqual(segments, expected)

  def test_polygon_centroid_rectangle(self):
    """Test centroid calculation for a rectangle."""
    # Rectangle from (0,0) to (10,10)
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    planner = LawnmowerAlgorithm()
    centroid = LawnmowerAlgorithm._polygon_centroid(poly)
    
    # Centroid should be at (5, 5)
    self.assertAlmostEqual(centroid[0], 5.0, places=10)
    self.assertAlmostEqual(centroid[1], 5.0, places=10)

  def test_polygon_centroid_triangle(self):
    """Test centroid calculation for a triangle."""
    # Triangle with vertices at (0,0), (10,0), (5,10)
    poly = [(0.0, 0.0), (10.0, 0.0), (5.0, 10.0), (0.0, 0.0)]
    planner = LawnmowerAlgorithm()
    centroid = LawnmowerAlgorithm._polygon_centroid(poly)
    
    # Centroid should be at (5, 10/3)
    self.assertAlmostEqual(centroid[0], 5.0, places=10)
    self.assertAlmostEqual(centroid[1], 3.3333333333333335, places=10)

  def test_polygon_centroid_degenerate(self):
    """Test centroid calculation for degenerate polygon (zero area)."""
    # Line segment
    poly = [(0.0, 0.0), (10.0, 0.0), (0.0, 0.0)]
    planner = LawnmowerAlgorithm()
    centroid = LawnmowerAlgorithm._polygon_centroid(poly)
    
    # Should fall back to arithmetic mean
    self.assertAlmostEqual(centroid[0], 5.0, places=10)
    self.assertAlmostEqual(centroid[1], 0.0, places=10)

  # Additional edge case tests

  def test_lawnmower_very_small_spacing(self):
    """Test lawnmower with very small spacing."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    path = planner.lawnmower(spacing=0.1, angle_deg=0.0)
    self.assertGreater(len(path), 0)

  def test_lawnmower_large_spacing(self):
    """Test lawnmower with spacing larger than polygon."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    path = planner.lawnmower(spacing=200.0, angle_deg=0.0)
    # With very large spacing, we might get an empty path or minimal path
    # This is expected behavior - just ensure it doesn't crash
    self.assertIsInstance(path, list)

  def test_lawnmower_negative_angle(self):
    """Test lawnmower with negative angle."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    path = planner.lawnmower(spacing=10.0, angle_deg=-45.0)
    self.assertGreater(len(path), 0)

  def test_lawnmower_large_angle(self):
    """Test lawnmower with large angle."""
    planner = LawnmowerAlgorithm(self.rect_polygon)
    path = planner.lawnmower(spacing=10.0, angle_deg=720.0)  # 2 full rotations
    self.assertGreater(len(path), 0)

  def test_resample_polyline_large_interval(self):
    """Test resample_polyline with interval larger than segment length."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
    
    resampled = LawnmowerAlgorithm.resample_polyline(points, interval=20.0)
    # With large interval, should return first and last points only
    self.assertEqual(len(resampled), 2)
    self.assertEqual(resampled[0], points[0])
    self.assertEqual(resampled[-1], points[-1])

  def test_resample_polyline_very_small_interval(self):
    """Test resample_polyline with very small interval."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (10.0, 0.0)]
    
    resampled = LawnmowerAlgorithm.resample_polyline(points, interval=0.1)
    # Should create many points
    self.assertGreater(len(resampled), 10)

  def test_headings_identical_points(self):
    """Test headings with identical consecutive points."""
    planner = LawnmowerAlgorithm()
    points = [(0.0, 0.0), (0.0, 0.0), (10.0, 0.0)]
    
    headings = LawnmowerAlgorithm.headings(points)
    self.assertEqual(len(headings), 3)
    # First heading should be 0 (default for identical points)
    self.assertAlmostEqual(headings[0], 0.0, places=10)

  def test_lawnmower_complex_polygon(self):
    """Test lawnmower with a more complex polygon (L-shape)."""
    l_polygon = [
      (0.0, 0.0),
      (20.0, 0.0),
      (20.0, 10.0),
      (10.0, 10.0),
      (10.0, 20.0),
      (0.0, 20.0)
    ]
    planner = LawnmowerAlgorithm(l_polygon)
    path = planner.lawnmower(spacing=5.0, angle_deg=0.0)
    self.assertGreater(len(path), 0)

  def test_lawnmower_triangle_polygon(self):
    """Test lawnmower with triangle polygon."""
    planner = LawnmowerAlgorithm(self.triangle_polygon)
    path = planner.lawnmower(spacing=5.0, angle_deg=0.0)
    self.assertGreater(len(path), 0)

  def test_scanline_intersections_edge_cases(self):
    """Test scanline intersections with edge cases."""
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    
    # Test scanline exactly at vertex
    intersections = LawnmowerAlgorithm._scanline_intersections(poly, 0.0)
    self.assertEqual(len(intersections), 2)
    
    # Test scanline exactly at edge
    intersections = LawnmowerAlgorithm._scanline_intersections(poly, 5.0)
    self.assertEqual(len(intersections), 2)

  def test_pairwise_segments_empty(self):
    """Test _pairwise_segments with empty list."""
    segments = LawnmowerAlgorithm._pairwise_segments([])
    self.assertEqual(segments, [])

  def test_pairwise_segments_single(self):
    """Test _pairwise_segments with single intersection."""
    xs = [5.0]
    segments = LawnmowerAlgorithm._pairwise_segments(xs)
    self.assertEqual(segments, [])

  def test_rotate_zero_angle(self):
    """Test rotation with zero angle (should return original point)."""
    point = (10.0, 5.0)
    rotated = LawnmowerAlgorithm._rotate(point, 0.0, (0.0, 0.0))
    self.assertAlmostEqual(rotated[0], point[0], places=10)
    self.assertAlmostEqual(rotated[1], point[1], places=10)

  def test_rotate_full_rotation(self):
    """Test rotation with full rotation (2π radians)."""
    point = (10.0, 5.0)
    rotated = LawnmowerAlgorithm._rotate(point, 6.283185307179586, (0.0, 0.0))
    self.assertAlmostEqual(rotated[0], point[0], places=10)
    self.assertAlmostEqual(rotated[1], point[1], places=10)


def point_in_polygon(point: Point, polygon: List[Point]) -> bool:
  """
  Check if a point is inside a polygon using ray casting algorithm.
  
  Parameters
  ----------
  point : Point
   The point (x, y) to test
  polygon : List[Point]
   List of polygon vertices as (x, y) tuples
   
  Returns
  -------
  bool
   True if point is inside polygon, False otherwise
  """
  x, y = point
  n = len(polygon)
  inside = False
  
  p1x, p1y = polygon[0]
  for i in range(1, n + 1):
   p2x, p2y = polygon[i % n]
   if y > min(p1y, p2y):
    if y < max(p1y, p2y):
     if x <= max(p1x, p2x):
      if p1y != p2y:
       xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
       if p1x == p2x or x <= xinters:
        inside = not inside
   p1x, p1y = p2x, p2y
   
  return inside


if __name__ == '__main__':
  unittest.main()
