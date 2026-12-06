import unittest

from release_policy import validate


class ReleasePolicyTests(unittest.TestCase):
    def test_regular_branch_keeps_version(self) -> None:
        validate("0.0.1", "0.0.1", "feat/browser")

    def test_regular_branch_cannot_change_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "use release/v0.0.2"):
            validate("0.0.1", "0.0.2", "feat/browser")

    def test_matching_release_branch_can_raise_version(self) -> None:
        validate("0.0.1", "0.0.2", "release/v0.0.2")

    def test_release_branch_must_match_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "use release/v0.0.2"):
            validate("0.0.1", "0.0.2", "release/v0.0.3")

    def test_release_branch_must_change_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "must change"):
            validate("0.0.1", "0.0.1", "release/v0.0.1")

    def test_release_version_must_increase(self) -> None:
        with self.assertRaisesRegex(ValueError, "must exceed"):
            validate("0.0.2", "0.0.1", "release/v0.0.1")

    def test_release_version_must_be_stable(self) -> None:
        with self.assertRaisesRegex(ValueError, "stable X.Y.Z"):
            validate("0.0.1", "0.0.2-rc.1", "release/v0.0.2-rc.1")


if __name__ == "__main__":
    unittest.main()
