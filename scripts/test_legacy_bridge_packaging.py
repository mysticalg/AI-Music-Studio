"""Check clean platform rosters and bridge runtime staging without proprietary assets."""
from pathlib import Path
import tempfile
import unittest

from build_bundled_vsti import LEGACY_BRIDGE_PRODUCTS, LEGACY_BRIDGE_RESOURCES, expected_plugin_count
from build_instrument_group import group_targets
from stage_studio_content import check_plugin_roster, check_windows_plugins

REPO = Path(__file__).resolve().parents[1]


class BridgePackagingChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mutagen-bridge-package-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, system):
        products = [name for group in range(1, 6)
                    for _, name in group_targets(REPO / "plugins/AdvancedVSTi/CMakeLists.txt", group)]
        if system == "Windows":
            products.extend(name for _, name in LEGACY_BRIDGE_PRODUCTS)
        for name in products:
            contents = self.root / (name + ".vst3") / "Contents"
            (contents / "Resources").mkdir(parents=True)
            if system == "Windows":
                (contents / "x86_64-win").mkdir()
                (contents / "x86_64-win" / (name + ".vst3")).write_bytes(b"fixture-module")
                (contents / "Resources/moduleinfo.json").write_text("{}")
        if system == "Windows":
            for _, name in LEGACY_BRIDGE_PRODUCTS:
                resources = self.root / (name + ".vst3") / "Contents/Resources"
                for resource in LEGACY_BRIDGE_RESOURCES:
                    (resources / resource).write_bytes(b"fixture-runtime-or-notice")

    def test_native_rosters_remain_forty(self):
        self.fixture("Linux")
        for system in ("Linux", "Darwin"):
            with self.subTest(system=system):
                self.assertEqual(expected_plugin_count(system), 40)
                self.assertEqual(len(check_plugin_roster(REPO, self.root, system)), 40)
        with self.assertRaises(ValueError):
            check_plugin_roster(REPO, self.root, "Windows")

    def test_windows_roster_includes_two_complete_bridges(self):
        self.fixture("Windows")
        self.assertEqual(expected_plugin_count("Windows"), 42)
        check_windows_plugins(REPO, self.root)
        with self.assertRaises(ValueError):
            check_plugin_roster(REPO, self.root, "Linux")

    def test_missing_helper_is_rejected(self):
        self.fixture("Windows")
        (self.root / "AI Legacy FX.vst3/Contents/Resources/legacy_bridge_x86.exe").unlink()
        with self.assertRaises(ValueError):
            check_windows_plugins(REPO, self.root)

    def test_private_content_is_rejected(self):
        self.fixture("Windows")
        (self.root / "AI Legacy Instrument.vst3/Contents/Resources/private.fxb").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "external content"):
            check_windows_plugins(REPO, self.root)

    def test_unexpected_binary_is_rejected(self):
        self.fixture("Windows")
        (self.root / "AI Legacy FX.vst3/Contents/Resources/third-party.dll").write_bytes(b"fixture")
        with self.assertRaises(ValueError):
            check_windows_plugins(REPO, self.root)


if __name__ == "__main__":
    unittest.main()
