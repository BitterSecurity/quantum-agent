import unittest

from release_policy import internal_dependency_errors, validate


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

    def test_internal_dependencies_must_pin_the_workspace_version(self) -> None:
        good = '[workspace.package]\nversion = "0.0.2"\n[workspace.dependencies]\na = { path = "crates/a", version = "=0.0.2" }\nserde = "1"\n'
        self.assertEqual(internal_dependency_errors(good), [])
        bad = good.replace('"=0.0.2"', '"=0.0.1"')
        self.assertEqual(len(internal_dependency_errors(bad)), 1)


if __name__ == "__main__":
    unittest.main()
