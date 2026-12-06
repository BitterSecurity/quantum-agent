import unittest

from release_policy import check


class ReleasePolicyTests(unittest.TestCase):
    def test_feature_branch_keeps_version(self):
        check("0.0.1", "0.0.1", "feat/graph-api")

    def test_feature_branch_cannot_change_version(self):
        with self.assertRaisesRegex(ValueError, "require a release"):
            check("0.0.1", "0.0.2", "feat/graph-api")

    def test_release_branch_must_match_new_version(self):
        check("0.0.1", "0.0.2", "release/v0.0.2")
        with self.assertRaisesRegex(ValueError, "must be named"):
            check("0.0.1", "0.0.2", "release/v0.0.3")

    def test_release_branch_must_change_version(self):
        with self.assertRaisesRegex(ValueError, "must change"):
            check("0.0.1", "0.0.1", "release/v0.0.1")


if __name__ == "__main__":
    unittest.main()
