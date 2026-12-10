"""setup.find_tool takes the virtualenv's own cmake before a PATH one and skips a cmake older than CMakeLists.txt needs (#3822),
and falls back to the pip package's real binary under site-packages when the Scripts launcher does not run: pip bakes the interpreter
that ran it into that launcher, so a venv made on top of another, later deleted, leaves a cmake.exe that answers nothing while pip
calls the package installed ("cmake / ninja not found after installing them", and `pip install -r requirements-build.txt` fixes
nothing).

    python -m unittest tools.test_setup_find_tool
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class FindTool(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name) / "venv" / "bin"
        self.bin.mkdir(parents=True)
        self.venv_python = self.bin / "python"

    def versions(self, table):
        return lambda path, name: table.get(str(path), (False, ()))

    def venv_tool(self, name="cmake"):
        return str(self.bin / (name + (".exe" if setup.WIN else "")))

    def find(self, table, on_path, name="cmake", venv_copy=True):
        if venv_copy:
            Path(self.venv_tool(name)).write_text("x")
        with mock.patch.object(setup.sys, "executable", str(self.venv_python)), \
                mock.patch.object(setup.shutil, "which", return_value=on_path), \
                mock.patch.object(setup, "_tool_version", side_effect=self.versions(table)), \
                mock.patch.object(setup.Path, "home", return_value=Path(self.tmp.name) / "home"):
            return setup.find_tool(name), setup.tool_usable(name)

    def test_the_virtualenv_copy_wins_over_an_old_system_cmake(self):
        got, usable = self.find({"/usr/bin/cmake": (True, (3, 22, 1)), self.venv_tool(): (True, (4, 1, 0))}, "/usr/bin/cmake")
        self.assertEqual(got, self.venv_tool())
        self.assertTrue(usable)

    def test_an_old_cmake_on_its_own_is_returned_but_not_usable(self):
        got, usable = self.find({"/usr/bin/cmake": (True, (3, 22, 1))}, "/usr/bin/cmake", venv_copy=False)
        self.assertEqual(got, "/usr/bin/cmake")                # the build would say "CMake 3.24 or higher is required"
        self.assertFalse(usable)                               # so setup installs the pip cmake first

    def test_a_new_enough_system_cmake_is_fine_without_a_venv_one(self):
        got, usable = self.find({"/usr/bin/cmake": (True, (3, 28, 3))}, "/usr/bin/cmake", venv_copy=False)
        self.assertEqual((got, usable), ("/usr/bin/cmake", True))

    def test_ninja_has_no_version_floor(self):
        got, usable = self.find({"/usr/bin/ninja": (True, (1, 10))}, "/usr/bin/ninja", "ninja", venv_copy=False)
        self.assertTrue(usable)

    def test_a_launcher_that_does_not_run_is_skipped(self):
        got, _ = self.find({self.venv_tool(): (False, ()), "/usr/bin/cmake": (True, (3, 30, 0))}, "/usr/bin/cmake")
        self.assertEqual(got, "/usr/bin/cmake")


class FindToolDeadPipLauncher(unittest.TestCase):
    """The PC this was found on: the venv was made over another, later deleted, so Scripts\\cmake.exe (a pip launcher) points at a
    python that is gone and answers nothing; setup stopped at "cmake / ninja not found after installing them".  The package's real
    binary under site-packages runs fine and is what the build should get."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.scripts = self.root / "venv" / "Scripts"
        self.scripts.mkdir(parents=True)
        (self.scripts / "python.exe").write_text("", encoding="utf-8")
        self.launcher = self.scripts / "cmake.exe"
        self.launcher.write_text("", encoding="utf-8")
        self.real = self.root / "site-packages" / "cmake" / "data" / "bin" / "cmake.exe"
        self.real.parent.mkdir(parents=True)
        self.real.write_text("", encoding="utf-8")

    def find(self, table):
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup.sys, "executable", str(self.scripts / "python.exe")), \
                mock.patch.object(setup.sysconfig, "get_paths", return_value={"purelib": str(self.root / "site-packages")}), \
                mock.patch.object(setup.shutil, "which", return_value=None), \
                mock.patch.object(setup.Path, "home", return_value=self.root / "home"), \
                mock.patch.object(setup, "_tool_version", side_effect=lambda path, name: table.get(str(path), (False, ()))):
            return setup.find_tool("cmake"), setup.tool_usable("cmake")

    def test_a_dead_launcher_falls_back_to_the_packages_real_binary(self):
        got, usable = self.find({str(self.real): (True, (4, 4, 3))})
        self.assertEqual(got, str(self.real))
        self.assertTrue(usable)                                  # so ensure_build_tools installs nothing and the compile goes on

    def test_a_launcher_that_runs_still_wins(self):
        got, _ = self.find({str(self.launcher): (True, (4, 4, 3)), str(self.real): (True, (4, 4, 3))})
        self.assertEqual(got, str(self.launcher))                # #3822 unchanged: the venv's own cmake comes first


if __name__ == "__main__":
    unittest.main()
