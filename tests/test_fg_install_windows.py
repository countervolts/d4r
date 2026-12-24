"""packaging/windows/fg_install.py: a game with its own DLSS-G keeps its Frame Generation setting as the switch, other
games get OptiScaler's DLSS-G output; where the game's plugins are looked for."""
import configparser
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fg_install', ROOT / 'packaging/windows/fg_install.py')
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


class FgInstallTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_steam_game_with_exe_outside_the_project(self):
        install = self.root / 'steamapps/common/PBZ'
        game = install / 'platform/steam'
        game.mkdir(parents=True)
        plugin = install / 'Engine/Plugins/Runtime/Nvidia/StreamlineCore/Binaries/ThirdParty/Win64/sl.dlss_g.dll'
        self.assertIsNone(fg.game_streamline(game))
        touch(game / 'OptiScaler/streamline/sl.dlss_g.dll')   # what this setup puts there for games without DLSS-G
        touch(install / 'd4r/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(game))
        touch(plugin)
        self.assertEqual(fg.game_streamline(game), plugin)

    def test_steam_search_stays_in_the_game(self):
        game = self.root / 'steamapps/common/A/bin'
        game.mkdir(parents=True)
        touch(self.root / 'steamapps/common/B/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(game))

    def test_other_stores(self):
        unreal = self.root / 'Games/Title/Project/Binaries/Win64'
        unreal.mkdir(parents=True)
        touch(self.root / 'Games/Other/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(unreal))
        plugin = self.root / 'Games/Title/Engine/Plugins/sl.dlss_g.dll'
        touch(plugin)
        self.assertEqual(fg.game_streamline(unreal), plugin)
        plain = self.root / 'Games/Plain'   # the .exe in the install root: nothing above it is searched
        plain.mkdir()
        self.assertEqual(fg.install_roots(plain), [plain])

    def test_settings_switch_both_ways(self):
        def read(text):
            parsed = configparser.ConfigParser(interpolation=None)
            parsed.read_string(text)
            return parsed
        text = '[FrameGen]\r\nEnabled=auto\r\nFGInput=auto\r\n[Spoofing]\r\nDxgi=auto\r\n[fakenvapi]\r\nForceReflex=auto\r\n'
        opti = fg.update_ini(text, fg.OPTISCALER)
        self.assertEqual(read(opti)['FrameGen']['FGOutput'], 'DLSSG')
        own = read(fg.update_ini(opti, fg.OPTISCALER_GAME))
        self.assertEqual((own['FrameGen']['Enabled'], own['FrameGen']['FGInput'], own['FrameGen']['FGOutput']),
                         ('false', 'nofg', 'nofg'))
        # the game's Reflex setting is followed (auto ran as force disable), through LatencyFlex by Reflex frame ids
        self.assertEqual((own['fakenvapi']['ForceReflex'], own['fakenvapi']['LowLatencyOutput'],
                          own['fakenvapi']['LatencyFlexMode'], own['Spoofing']['StreamlineSpoofing']),
                         ('0', '2', '2', 'auto'))
        self.assertEqual({(s, k) for s, k, _ in fg.OPTISCALER}, {(s, k) for s, k, _ in fg.OPTISCALER_GAME})


if __name__ == '__main__':
    unittest.main()
