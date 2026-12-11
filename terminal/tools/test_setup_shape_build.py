"""#6952: a shape engine compiled with --build (strata-inkling, strata-hy4) gets code for the cards in the PC, like the Strata engine.
Its CMake step had no CMAKE_CUDA_ARCHITECTURES, so engine/cmake/backends/cuda.cmake built it for sm_120 only, and on an RTX 3090
strata-inkling launched no kernel and answered "!!!!" at ~1,000 tok/s.

    python -m unittest tools.test_setup_shape_build
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import qwen4_family, shape_engine  # noqa: E402

NVCC = "/usr/local/cuda-13.1/bin/nvcc"


def card(index, arch, vram=24.0):
    return {"index": index, "arch": arch, "vram_gb": vram, "name": f"card{index}"}


class ShapeEngineBuild(unittest.TestCase):
    def build(self, shape, gpu, *, hip=False, cards=(), nvcc=NVCC):
        """build_shape_engine with the commands recorded instead of run; returns (the CMake configure command, the install_build_tools mock)."""
        tools = mock.Mock(return_value=(nvcc, None))
        cmds = []
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:                   # the compile: leave the executable where the build puts it
                    exe = src / f"build-{shape}" / shape_engine.exe_name(shape)
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("", encoding="utf-8")

            with mock.patch.object(setup, "engine_src", return_value=src), \
                    mock.patch.object(setup, "home", return_value=home), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "gpus", return_value=list(cards)), \
                    mock.patch.object(setup, "install_build_tools", tools), \
                    mock.patch.object(setup.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                    mock.patch.object(setup.sys, "platform", "linux"), \
                    contextlib.redirect_stdout(io.StringIO()):
                setup.build_shape_engine(shape, gpu, hip, 13, True)
        return cmds[0], tools

    def test_inkling_is_built_for_the_card_in_the_pc(self):
        cfg, tools = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertEqual(tools.call_args.args[0]["archs"], [86])
        self.assertEqual(tools.call_args.args[0]["toolkit"], 13)

    def test_hy4_is_built_for_the_card_in_the_pc(self):
        cfg, _ = self.build(shape_engine.HY4_SHAPE, {"arch": 89, "archs": [89]}, cards=[card(0, 89)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)

    def test_every_usable_card_in_the_pc_gets_code(self):
        cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86), card(1, 120, 32.0)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;120", cfg)

    def test_windows_paths_get_forward_slashes(self):
        """#5694: CMake stops on a back-slashed CMAKE_CUDA_COMPILER, and this configure does not go through cmake_build."""
        nvcc = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe"
        with mock.patch.object(setup, "WIN", True):
            cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)], nvcc=nvcc)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/nvcc.exe", cfg)

    def test_hip_gets_no_cuda_options(self):
        for shape in (shape_engine.INKLING_SHAPE, shape_engine.HY4_SHAPE):
            cfg, tools = self.build(shape, {"arch": 86, "archs": [86]}, hip=True)
            self.assertFalse([d for d in cfg if d.startswith("-DCMAKE_CUDA")], shape)
            tools.assert_not_called()


class Qwen4ShapeBuild(unittest.TestCase):
    """q4_lite is TWO programs: `strata` (engine/ at the q4_lite geometry) and `strata-q4-lite`
    (engine/src/q4lite). --build has to compile both, or a Qwen4 model falls through to the
    downloaded component.  The picture reader (strata-vision) joins them: without it beside the
    engines, install_qwen4_gguf silently turns pictures off.  cmake_build is recorded instead of
    run: it would compile."""

    def build(self, gpu, *, hip=False, cards=(), nvcc=NVCC, win=None, vision_fails=False, floor="", toolkit=13):
        tools = mock.Mock(return_value=(nvcc, "/opt/vcvars64.bat"))
        calls = []

        def fake_cmake_build(src, bdir, target, defs, vcvars, bat_name):
            calls.append((src, Path(bdir), target, list(defs), vcvars))
            if target == "strata-vision" and vision_fails:
                raise RuntimeError("no compiler in this fantasy")
            if Path(bdir).name.startswith("build-vision"):
                exe = Path(bdir) / "bin" / setup.VEXE      # the vision project lands its exe in bin/
            else:
                exe = Path(bdir) / qwen4_family.program_file(target)
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_text("", encoding="utf-8")

        tmp = tempfile.mkdtemp()                       # not a with-block: the caller reads the staged files after this returns
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
        (src / "src" / "q4lite").mkdir(parents=True)
        (src / "CMakeLists.txt").write_text("", encoding="utf-8")
        (src / "src" / "q4lite" / "CMakeLists.txt").write_text("", encoding="utf-8")
        home.mkdir()
        patches = [mock.patch.object(setup, "engine_src", return_value=src),
                   mock.patch.object(setup, "home", return_value=home),
                   mock.patch.object(setup, "ROOT", home),              # build-vision-q4_lite lands in the fake repo root
                   mock.patch.object(setup, "gpus", return_value=list(cards)),
                   mock.patch.object(setup, "install_build_tools", tools),
                   mock.patch.object(setup, "cpu_info", return_value=("test CPU", True, False)),
                   mock.patch.object(setup, "cpu_floor", return_value=floor),
                   mock.patch.object(setup, "cmake_build", side_effect=fake_cmake_build)]
        if win is not None:
            patches.append(mock.patch.object(setup, "WIN", win))
        warned = []
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(setup, "warn", side_effect=lambda *a, **k: warned.append(" ".join(map(str, a)))))
            out = setup.build_shape_engine(qwen4_family.SHAPE, gpu, hip, toolkit, True)
        meta = __import__("json").loads((out / "BUILD.json").read_text(encoding="utf-8")) if out else None
        return calls, meta, out, warned

    def test_both_programs_get_compiled_and_staged(self):
        calls, meta, _out, _warned = self.build({"arch": 89, "archs": [89]}, cards=[card(0, 89)])
        self.assertEqual([c[2] for c in calls], ["strata", "strata-q4-lite", "strata-vision"])
        self.assertTrue(str(calls[1][0]).replace("\\", "/").endswith("engine/src/q4lite"), calls[1][0])
        self.assertTrue((calls[0][1].parent.parent / "terminal" / "engine-q4_lite" / qwen4_family.EXE).is_file())
        self.assertEqual(meta["programs"], ["strata", "strata-q4-lite"])
        self.assertEqual(meta["shape"], "q4_lite")
        self.assertEqual(calls[0][4], "/opt/vcvars64.bat")       # the vcvars install_build_tools handed back (#881)

    def test_the_geometry_and_arch_switches_are_there(self):
        calls, _meta, _out, _warned = self.build({"arch": 89, "archs": [89]}, cards=[card(0, 89), card(1, 120, 32.0)])
        first, second = " ".join(calls[0][3]), " ".join(calls[1][3])
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", first)
        self.assertIn("-DQ4LITE_CUDA_ARCH=89;120", second)
        self.assertIn("-DQ4LITE_VENDORED_ZSTD=ON", second)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89;120", first)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", second)

    def test_windows_paths_get_forward_slashes(self):
        """#5694 applies here too: this configure names the toolkit in a -D value."""
        nvcc = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe"
        calls, _meta, _out, _warned = self.build({"arch": 86, "archs": [86]}, cards=[card(0, 86)], nvcc=nvcc, win=True)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/nvcc.exe", " ".join(calls[0][3]))
        self.assertIn("-DCMAKE_TRY_COMPILE_CONFIGURATION=Release", " ".join(calls[1][3]))   # the C1902 workaround on MSVC

    def test_the_picture_reader_is_built_native_and_staged(self):
        """docs/QWEN4_35B.md section 10: Qwen4-35B-A3B's pictures need strata-vision beside the engines, or
        install_qwen4_gguf turns them off.  Native CPU build, the vcvars the engines compiled under."""
        calls, _meta, out, warned = self.build({"arch": 89, "archs": [89]}, cards=[card(0, 89)], win=True)
        vision = calls[-1]
        self.assertEqual(vision[2], "strata-vision")
        self.assertEqual(vision[4], "/opt/vcvars64.bat")
        defs = " ".join(vision[3])
        self.assertIn("-DSTRATA_VISION_CUDA=OFF", defs)               # the CPU tower (qwen4 has no GPU reader path in setup)
        self.assertIn("-DSTRATA_PORTABLE=OFF", defs)                  # this PC's own CPU, like docs section 10
        self.assertTrue((out / setup.VEXE).is_file())
        self.assertEqual(warned, [])

    def test_a_failing_picture_reader_leaves_the_engines_built(self):
        """A vision compile failure must not lose the engine pair: the build result stands, with a warning."""
        calls, meta, out, warned = self.build({"arch": 89, "archs": [89]}, cards=[card(0, 89)], win=True, vision_fails=True)
        self.assertEqual([c[2] for c in calls], ["strata", "strata-q4-lite", "strata-vision"])
        self.assertEqual(meta["programs"], ["strata", "strata-q4-lite"])
        self.assertTrue((out / qwen4_family.EXE).is_file())
        self.assertFalse((out / setup.VEXE).is_file())
        self.assertTrue(warned and "strata-vision" in warned[0], warned)

    def test_hip_and_mac_keep_the_downloaded_component(self):
        for hip, plat in ((True, "linux"), (False, "darwin")):
            with mock.patch.object(setup.sys, "platform", plat), contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(setup.build_shape_engine(qwen4_family.SHAPE, {"arch": 86, "archs": [86]}, hip, 13, True))

    def test_a_pascal_card_gets_the_experimental_engine_build(self):
        """A GTX 1070 Ti (sm_61) could not be built at all: without -DSTRATA_EXPERIMENTAL_SM60=ON, which the Strata
        engine's own build gets from engine_defs(), engine/cmake/backends/cuda.cmake stops at configure."""
        calls, _meta, _out, _warned = self.build({"arch": 61, "archs": [61]}, cards=[card(0, 61, 8.0)])
        self.assertIn("-DSTRATA_EXPERIMENTAL_SM60=ON", " ".join(calls[0][3]))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61", " ".join(calls[0][3]))

    def test_a_cuda_12_toolkit_gets_the_same_build(self):
        """CUDA 12 builds the engine that admits the older cards, whatever the card: same definition, same path."""
        calls, _meta, _out, _warned = self.build({"arch": 86, "archs": [86]}, cards=[card(0, 86)], toolkit=12)
        self.assertIn("-DSTRATA_EXPERIMENTAL_SM60=ON", " ".join(calls[0][3]))

    def test_an_older_cpu_gets_the_isa_floor_in_both_programs(self):
        """An Ivy Bridge host (no AVX2) died two ways: the engine refused the AVX2 CPU kernels, and the q4lite
        project compiled sk_codecs.cpp with -mavx2 unconditionally.  Both now take setup's floor."""
        calls, _meta, _out, _warned = self.build({"arch": 61, "archs": [61]}, cards=[card(0, 61, 8.0)], floor="avx")
        self.assertIn("-DSTRATA_ISA_FLOOR=avx", " ".join(calls[0][3]))
        self.assertIn("-DQ4LITE_ISA_FLOOR=avx", " ".join(calls[1][3]))
        self.assertNotIn("-mavx2", " ".join(calls[1][3]))
        # "none" (SSE4.2: Nehalem / Westmere) wants the same tier: the project's "avx" floor adds no -m flags at all
        calls, *_ = self.build({"arch": 61, "archs": [61]}, cards=[card(0, 61, 8.0)], floor="none")
        self.assertIn("-DSTRATA_ISA_FLOOR=none", " ".join(calls[0][3]))
        self.assertIn("-DQ4LITE_ISA_FLOOR=avx", " ".join(calls[1][3]))

    def test_the_host_compiler_of_cuda_12_reaches_both_programs(self):
        """#1645: CC/CXX/CUDAHOSTCXX have to travel as -D definitions, or a build folder's first configure is the
        only place they are seen and CUDA 12.8 dies at the last step on a distro g++ that is too new."""
        with mock.patch.dict(setup.os.environ, {"CXX": "g++-14", "CUDAHOSTCXX": ""}):
            calls, _meta, _out, _warned = self.build({"arch": 61, "archs": [61]}, cards=[card(0, 61, 8.0)])
        for name in ("strata", "strata-q4-lite"):
            defs = " ".join(next(c[3] for c in calls if c[2] == name))
            self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=g++-14", defs, name)

    def test_a_current_pc_gets_none_of_the_older_hardware_switches(self):
        """The default path stays as it was: no SM60, no ISA floor, no host compiler."""
        calls, _meta, _out, _warned = self.build({"arch": 89, "archs": [89]}, cards=[card(0, 89)])
        for name in ("strata", "strata-q4-lite"):
            defs = " ".join(next(c[3] for c in calls if c[2] == name))
            self.assertNotIn("SM60", defs, name)
            self.assertNotIn("ISA_FLOOR", defs, name)
            self.assertNotIn("HOST_COMPILER", defs, name)


if __name__ == "__main__":
    unittest.main()
