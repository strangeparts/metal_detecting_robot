"""Unit tests for loading the NTRIP credentials file."""

import json
import os
import tempfile
import unittest

import config


class LoadNtripCredentialsTest(unittest.TestCase):

  def setUp(self):
    self.dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.dir.cleanup)
    self.path = os.path.join(self.dir.name, "ntrip_credentials.json")

  def write(self, text):
    with open(self.path, "w") as f:
      f.write(text)

  def test_reads_user_and_password(self):
    self.write(json.dumps({"user": "someone", "password": "s3cret"}))
    self.assertEqual(config.load_ntrip_credentials(self.path), ("someone", "s3cret"))

  def test_missing_file_is_logged_not_raised(self):
    with self.assertLogs("config", level="ERROR") as logs:
      self.assertEqual(config.load_ntrip_credentials(self.path), ("", ""))
    self.assertIn("No NTRIP credentials file", logs.output[0])

  def test_bad_contents_are_logged_not_raised(self):
    for text in ("not json", "[]", json.dumps({"user": "x"}),
                 json.dumps({"user": "", "password": "p"}), json.dumps({"user": 1, "password": "p"})):
      with self.subTest(text=text):
        self.write(text)
        with self.assertLogs("config", level="ERROR") as logs:
          self.assertEqual(config.load_ntrip_credentials(self.path), ("", ""))
        self.assertIn("Unreadable NTRIP credentials file", logs.output[0])

  def test_default_path_is_the_repo_root(self):
    here = os.path.dirname(os.path.abspath(__file__))
    self.assertEqual(str(config.NTRIP_CREDENTIALS_FILE),
                     os.path.join(os.path.dirname(here), "ntrip_credentials.json"))


if __name__ == "__main__":
  unittest.main()
