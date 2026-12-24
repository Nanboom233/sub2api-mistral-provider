#!/usr/bin/env python3
"""Check automatic composition and failure propagation with local fixtures."""

import importlib.util
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plugin_build", ROOT / "scripts/build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

BASE = "first\none\ntwo\nthree\nmiddle\nfour\nfive\nsix\nlast\n"
TAG = "v1.2.3-rc.4"


def edit_patch(before, after):
    return (
        "diff --git a/shared.txt b/shared.txt\n--- a/shared.txt\n+++ b/shared.txt\n"
        f"@@ -1,4 +1,4 @@\n-{before}\n+{after}\n one\n two\n three\n"
    )


class BuildTests(unittest.TestCase):
    def build_env(self, events, **overrides):
        return patch.dict(build.os.environ, GOWORK="off", SUB2API_TEST_EVENTS=str(events), **overrides)

    def fixture(self, directory):
        root = directory / "project"
        root.mkdir()
        (root / "scripts/installer").mkdir(parents=True)
        (root / "scripts/installer/main.go").write_text("package main\nfunc main() {}\n")
        (root / "LICENSE").write_text("common license\n")
        (root / "licenses").mkdir()
        (root / "licenses/notice.txt").write_text("common notice\n")
        for name in ("zeta", "alpha", "template"):
            plugin = root / "plugins" / name
            plugin.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(plugin)], check=True)
            subprocess.run(["git", "config", "-f", str(root / ".gitmodules"), f"submodule.{name}.path", f"plugins/{name}"], check=True)
            (plugin / "patches").mkdir()
            (plugin / "LICENSE").write_text(name + " license\n")
            (plugin / "licenses").mkdir()
            (plugin / "licenses/notice.txt").write_text(name + " notice\n")
        alpha = root / "plugins/alpha/patches"
        (alpha / "z.patch").write_text(edit_patch("first-alpha", "first-final"))
        (alpha / "a.patch").write_text(edit_patch("first", "first-alpha"))
        (root / "plugins/zeta/patches/change.patch").write_text(
            "diff --git a/shared.txt b/shared.txt\n--- a/shared.txt\n+++ b/shared.txt\n"
            "@@ -6,4 +6,4 @@\n-four\n+four-zeta\n five\n six\n last\n"
        )
        for owner in (root, root / "plugins/alpha"):
            (owner / "tests").mkdir()
            (owner / "assets").mkdir()
            (owner / "assets/fixture.json").write_text('{"value":21}\n')
            (owner / "tests/test_a.py").write_text(
                "import os\nfrom pathlib import Path\n"
                "source = Path(os.environ['SUB2API_SOURCE'])\n"
                "assert 'first-final' in (source / 'shared.txt').read_text()\n"
                "assert 'four-zeta' in (source / 'shared.txt').read_text()\n"
                "assert not os.environ.get('GOOS')\n"
                "assert os.environ['SUB2API_BUILD_VERSION'] == '1.2.3-rc.4'\n"
                "assert (Path(os.environ['SUB2API_ASSETS']) / 'fixture.json').is_file()\n"
                f"with open({str(root / 'events')!r}, 'a') as log: log.write({owner.name!r} + ':python\\n')\n"
            )
            (owner / "tests/test_b.go").write_text(
                'package main\nimport ("os"; "fmt"; "path/filepath")\nfunc main() {\n'
                ' owner := filepath.Base(filepath.Dir(os.Getenv("SUB2API_ASSETS")))\n'
                ' f, err := os.OpenFile(os.Getenv("SUB2API_TEST_EVENTS"), os.O_APPEND|os.O_WRONLY, 0600)\n'
                ' if err != nil { panic(err) }; defer f.Close(); fmt.Fprintln(f, owner + ":go")\n}\n'
            )
        event_path = json.dumps(str(root / "events"))
        native = root / "plugins/alpha/tests"
        (native / "test_c_first_test.go").write_text(
            "// sub2api-package: backend/internal/eval\n"
            'package eval\nimport ("fmt"; "os"; "testing")\n'
            "func TestFirst(t *testing.T) {\n"
            ' if value() != 21 || upstreamPrivateFixture() != 21 { t.Fatal("private package context was lost") }\n'
            ' record(t, "alpha:native-first")\n}\n'
            "func record(t *testing.T, value string) {\n"
            ' f, err := os.OpenFile(os.Getenv("SUB2API_TEST_EVENTS"), os.O_APPEND|os.O_WRONLY, 0600)\n'
            " if err != nil { t.Fatal(err) }; defer f.Close(); fmt.Fprintln(f, value)\n}\n"
        )
        (native / "test_c_second_test.go").write_text(
            "// sub2api-package: backend/internal/eval\n"
            'package eval\nimport "testing"\n'
            'func TestSecond(t *testing.T) { record(t, "alpha:native-second") }\n'
        )
        (native / "test_d_ui.cjs").write_text(
            'const assert = require("node:assert/strict");\n'
            'assert.ok(process.env.SUB2API_SOURCE);\n'
            f'require("node:fs").appendFileSync({event_path}, "alpha:node\\n");\n'
        )
        (native / "test_e_quota.test.ts").write_text("import './native_fixture'\n")
        (native / "native_fixture.ts").write_text("export const fixture = 21\n")
        (native / "test_build.py").write_text("raise AssertionError('duplicate common build test')\n")
        (native / "test_installer_test.go").write_text("duplicate common installer test\n")
        template = root / "plugins/template/tests"
        template.mkdir()
        (template / "test_a.py").write_text("raise AssertionError('empty template participated')\n")
        seed = directory / "seed"
        (seed / "backend").mkdir(parents=True)
        (seed / "frontend").mkdir()
        (seed / "frontend/src").mkdir()
        (seed / "frontend/package.json").write_text('{"pnpm":{"overrides":{"fixture":"1.0.0"}}}\n')
        (seed / "backend/go.mod").write_text(
            "module fixture\n\ngo 1.27.0\n\nrequire (\n\tgithub.com/klauspost/compress v1.20.2\n)\n"
        )
        (seed / "backend/internal/eval").mkdir(parents=True)
        (seed / "backend/internal/eval/eval.go").write_text("package eval\nfunc value() int { return 21 }\n")
        (seed / "backend/internal/eval/unrelated_test.go").write_text(
            'package eval\nimport "testing"\n'
            "func upstreamPrivateFixture() int { return 21 }\n"
            'func TestUnrelated(t *testing.T) { t.Fatal("unrelated upstream suite executed") }\n'
        )
        (seed / "shared.txt").write_text(BASE)
        output = root / "dist/build"
        output.mkdir(parents=True)
        (output / "linux-amd64").mkdir()
        for name in (build.artifact_name("linux", "amd64", TAG), build.artifact_name("linux", "amd64", TAG, installer=True)):
            (output / "linux-amd64" / name).write_text("previous " + name)
        return root, seed

    def runner(self, seed, calls, failure=None, output=None, trace_installer=None):
        real_run = build.run

        def run(argv, cwd, env=None):
            args = list(map(str, argv))
            calls.append(args)
            if args[:2] in (["go", "build"], ["go", "test"]):
                self.assertEqual("GOCACHE" in env, "GOCACHE" in build.os.environ)
                self.assertEqual(env.get("GOCACHE"), build.os.environ.get("GOCACHE"))
            if args[:2] == ["git", "clone"]:
                if failure == "source":
                    raise subprocess.CalledProcessError(1, args)
                self.assertEqual(args[2:6], ["--depth", "1", "--branch", TAG])
                shutil.copytree(seed, Path(args[-1]))
            elif args[:2] == ["git", "checkout"]:
                self.assertEqual(args[2:], ["--detach", f"refs/tags/{TAG}"])
            elif args[0] == "corepack":
                if failure == "dependency":
                    raise subprocess.CalledProcessError(1, args)
                if args[2:5] == ["exec", "vitest", "run"]:
                    suite = Path(cwd) / args[5]
                    self.assertEqual(suite.read_text(), "import './native_fixture'\n")
                    self.assertTrue((suite.parent / "native_fixture.ts").is_file())
                    if failure == "vue":
                        raise subprocess.CalledProcessError(1, args)
                    with (seed.parent / "project/events").open("a") as log:
                        log.write("alpha:vue\n")
            elif args[:2] == ["go", "vet"]:
                self.assertEqual(args[2:], ["./internal/server", "./internal/server/routes", "./internal/web"])
            elif args[:2] in (["go", "get"], ["go", "mod"]):
                pass
            elif args[:2] == ["go", "build"]:
                if args[-1] == ".":
                    self.assertIn(f"-gcflags={build.INSTALLER_GCFLAGS}", args)
                    system, arch = env["GOOS"], env["GOARCH"]
                    expected_payloads = (
                        [f"linux-{arch}.zst"]
                        if system == "linux"
                        else sorted([f"linux-{arch}.zst", f"{system}-{arch}.patch.zst"])
                    )
                    selected = sorted(path.name for path in (Path(cwd) / "payloads").iterdir())
                    self.assertEqual(selected, expected_payloads)
                    for name in selected:
                        self.assertEqual((Path(cwd) / "payloads" / name).read_bytes()[:4], b"\x28\xb5\x2f\xfd")
                else:
                    self.assertNotIn(f"-gcflags={build.INSTALLER_GCFLAGS}", args)
                if failure == "server" and args[-1] != "." or failure == "installer" and args[-1] == ".":
                    raise subprocess.CalledProcessError(1, args)
                self.assertIn((env["GOOS"], env["GOARCH"]), build.TARGETS)
                self.assertEqual(env["CGO_ENABLED"], "0")
                metadata = "main.buildVersion" if args[-1] == "." else "main.Version"
                self.assertIn(f"{metadata}=1.2.3-rc.4", next(arg for arg in args if arg.startswith("-ldflags=")))
                if failure != "publish-missing" or args[-1] != ".":
                    Path(args[args.index("-o") + 1]).write_bytes(b"built output")
            elif trace_installer is not None and args[:2] == ["go", "test"] and Path(cwd).name == "installer":
                completed = subprocess.run(
                    ["go", "test", "-x", *args[2:]], cwd=cwd, env=env, text=True, capture_output=True, check=False,
                )
                if completed.returncode != 0:
                    sys.stderr.write(completed.stdout)
                    sys.stderr.write(completed.stderr)
                    raise subprocess.CalledProcessError(completed.returncode, completed.args)
                trace_installer.append(completed.stderr)
            else:
                if output is None:
                    real_run(argv, cwd, env)
                else:
                    print("+ " + " ".join(args), flush=True)
                    subprocess.run(args, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)

        return run

    def test_combined_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root, seed = self.fixture(directory)
            workspace = directory / "workspace"
            workspace.mkdir()
            calls = []
            response = io.BytesIO(json.dumps({"tag_name": TAG}).encode())
            with patch.dict(build.os.environ, {"UPSTREAM_TAG": ""}), patch.object(build.urllib.request, "urlopen", return_value=response) as lookup:
                tag = build.resolve_upstream_tag()
                lookup.assert_called_once()
                request = lookup.call_args.args[0]
                self.assertEqual(request.full_url, "https://api.github.com/repos/Wei-Shaw/sub2api/releases/latest")
                self.assertFalse(request.has_header("Authorization"))
            self.assertEqual(build.build_environment(TAG)["GOFLAGS"], "-mod=readonly -trimpath -gcflags=all=-dwarf=false")
            selected = ["darwin-arm64"]
            with (
                patch.object(build, "run", self.runner(seed, calls)),
                patch.object(build.platform, "machine", return_value="x86_64"),
                self.build_env(root / "events", GITHUB_OUTPUT=str(directory / "outputs")),
            ):
                build.run_stage(root, workspace, "source", tag, selected)
                outputs = dict(line.split("=", 1) for line in (directory / "outputs").read_text().splitlines())
                self.assertEqual(outputs, {"tag": TAG, "pnpm": build.PNPM, "platforms": "darwin-arm64"})
                self.assertTrue(all(path.read_text().startswith("previous ") for path in (root / "dist/build/linux-amd64").iterdir()))
                artifacts = build.run_stage(root, workspace, "resume", tag, selected)
            self.assertEqual([item.read_bytes() for item in artifacts], [b"built output"] * 2)
            expected = {
                f"darwin-arm64/sub2api-plugins{'-installer' if installer else ''}-{TAG}-darwin-arm64"
                for installer in (False, True)
            }
            self.assertEqual({item.relative_to(root / "dist/build").as_posix() for item in artifacts}, expected)
            self.assertEqual((root / "events").read_text().splitlines(), [
                "alpha:python", "alpha:go", "alpha:native-first", "alpha:native-second",
                "alpha:node", "alpha:vue", "project:python", "project:go",
            ])
            native_calls = [call for call in calls if call[:2] == ["go", "test"]]
            self.assertEqual(len(native_calls), 1)
            self.assertNotIn(f"-gcflags={build.INSTALLER_GCFLAGS}", native_calls[0])
            self.assertFalse(any(arg.startswith("-ldflags=-X sub2api-plugins-installer.buildVersion=") for arg in native_calls[0]))
            self.assertEqual(native_calls[0][native_calls[0].index("-run") + 1], "^(TestFirst|TestSecond)$")
            self.assertFalse((workspace / "source/backend/internal/eval/test_c_first_test.go").exists())
            self.assertEqual(list((workspace / "source/frontend/src").iterdir()), [])
            patches = [Path(call[-1]).name for call in calls if call[:2] == ["git", "apply"]]
            self.assertEqual(patches, ["a.patch", "z.patch", "change.patch"])
            go_get, = [call for call in calls if call[:2] == ["go", "get"]]
            self.assertEqual(go_get, ["go", "get", build.PTERM, f"{build.ZSTD_MODULE}@v1.20.2"])
            self.assertEqual(sum(call[:2] == ["go", "build"] and call[-1] == "." for call in calls), 1)
            self.assertEqual(sum(call[:2] == ["go", "build"] and call[-1] != "." for call in calls), 3)
            for namespace, owner in (("", "common"), ("alpha/", "alpha"), ("zeta/", "zeta")):
                license_dir = workspace / "installer/licenses" / namespace
                self.assertEqual((license_dir / "LICENSE").read_text(), owner + " license\n")
                self.assertEqual((license_dir / "notice.txt").read_text(), owner + " notice\n")
            self.assertEqual((seed / "shared.txt").read_text(), BASE)
            self.assertFalse((workspace / "installer/licenses/template").exists())
            settings = json.loads((workspace / "source/frontend/pnpm-workspace.yaml").read_text())
            self.assertEqual(settings["overrides"], {"fixture": "1.0.0"})
            self.assertTrue(settings["dangerouslyAllowAllBuilds"])
            with patch.dict(build.os.environ, {"UPSTREAM_TAG": TAG}, clear=True), patch.object(build, "ROOT", root), patch.object(build.sys, "argv", ["build.py"]), patch.object(build, "build", return_value=artifacts) as complete, redirect_stdout(io.StringIO()):
                self.assertEqual(build.main(), 0)
                self.assertEqual(complete.call_args.args[2:], (TAG, [
                    "linux-amd64", "linux-arm64", "darwin-amd64", "darwin-arm64", "windows-amd64",
                ]))

    def test_standalone_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root, seed = self.fixture(directory)
            plugin = root / "plugins/alpha"
            (plugin / "scripts/installer").mkdir(parents=True)
            (plugin / "scripts/installer/main.go").write_text(
                'package main\nimport "embed"\n'
                "//go:embed payloads licenses\nvar assets embed.FS\n"
                "var buildVersion string\nfunc main() {}\n"
            )
            (plugin / "tests/test_a.py").write_text(
                "import os\nfrom pathlib import Path\n"
                "source = Path(os.environ['SUB2API_SOURCE'])\n"
                "assert 'first-final' in (source / 'shared.txt').read_text()\n"
                "assert 'four-zeta' not in (source / 'shared.txt').read_text()\n"
                f"with open({str(root / 'events')!r}, 'a') as log: log.write('alpha:python\\n')\n"
            )
            (plugin / "tests/test_build.py").write_text(
                f"with open({str(root / 'events')!r}, 'a') as log: log.write('alpha:common-build\\n')\n"
            )
            (plugin / "tests/test_installer_test.go").write_text(
                "// sub2api-package: installer\n"
                'package main\nimport ("fmt"; "os"; "testing")\n'
                "func TestCommonInstaller(t *testing.T) {\n"
                ' f, err := os.OpenFile(os.Getenv("SUB2API_TEST_EVENTS"), os.O_APPEND|os.O_WRONLY, 0600)\n'
                ' if err != nil { t.Fatal(err) }; defer f.Close(); fmt.Fprintln(f, "alpha:common-installer")\n}\n'
            )
            workspace = directory / "workspace"
            workspace.mkdir()
            calls = []
            traces = []
            with (
                patch.object(build, "run", self.runner(seed, calls, trace_installer=traces)),
                patch.object(build.platform, "machine", return_value="x86_64"),
                self.build_env(root / "events", UPSTREAM_TAG=TAG),
                patch.object(build.urllib.request, "urlopen") as lookup,
            ):
                tag = build.resolve_upstream_tag()
                lookup.assert_not_called()
                selected = ["linux-amd64"]
                artifacts = build.build(plugin, workspace, tag, selected)
            self.assertEqual([item.read_bytes() for item in artifacts], [b"built output"] * 2)
            self.assertEqual((root / "events").read_text().splitlines(), [
                "alpha:python", "alpha:go", "alpha:native-first", "alpha:native-second",
                "alpha:node", "alpha:vue", "alpha:common-build", "alpha:common-installer",
            ])
            installer_test, = [call for call in calls if call[:2] == ["go", "test"] and "^(TestCommonInstaller)$" in call]
            self.assertIn(f"-gcflags={build.INSTALLER_GCFLAGS}", installer_test)
            self.assertIn(f"-ldflags=-X sub2api-plugins-installer.buildVersion={TAG.removeprefix('v')}", installer_test)
            self.assertEqual(len(traces), 1)
            work_ids = re.findall(
                r'compile(?:\.exe)?"? -o "?\$WORK(?:\\+|/)(b\d+)(?:\\+|/)_pkg_\.a\b[^\n]*-p sub2api-plugins-installer\b[^\n]*-buildid=',
                traces[0],
            )
            self.assertTrue(work_ids)
            for work_id in set(work_ids):
                self.assertIsNone(re.search(rf'cp "?\$WORK(?:\\+|/){work_id}(?:\\+|/)_pkg_\.a\b', traces[0]))
            patches = [Path(call[-1]).name for call in calls if call[:2] == ["git", "apply"]]
            self.assertEqual(patches, ["a.patch", "z.patch"])
            self.assertEqual((workspace / "installer/licenses/LICENSE").read_text(), "alpha license\n")
            self.assertFalse((workspace / "installer/licenses/alpha").exists())

    def test_failures_stop_publication(self):
        for failure in ("release", "source", "dependency", "patch", "test", "native", "vue", "server", "installer", "publish-missing"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                root, seed = self.fixture(directory)
                if failure == "patch":
                    (root / "plugins/alpha/patches/a.patch").write_text(edit_patch("wrong original", "rejected"))
                if failure == "test":
                    (root / "plugins/alpha/tests/test_a.py").write_text("raise SystemExit(17)\n")
                if failure == "native":
                    native = root / "plugins/alpha/tests/test_c_first_test.go"
                    native.write_text(native.read_text().replace('record(t, "alpha:native-first")', 't.Fatal("native fixture failure")'))
                workspace = directory / "workspace"
                workspace.mkdir()
                calls = []
                with tempfile.TemporaryFile(mode="w+") as output:
                    try:
                        with (
                            redirect_stdout(output), redirect_stderr(output),
                            patch.object(build, "run", self.runner(seed, calls, failure, output)),
                            self.build_env(root / "events", UPSTREAM_TAG=""),
                            patch.object(build.urllib.request, "urlopen", side_effect=OSError("Release lookup failed")),
                        ):
                            with self.assertRaises((OSError, RuntimeError, subprocess.CalledProcessError)) as caught:
                                tag = build.resolve_upstream_tag() if failure == "release" else TAG
                                build.build(root, workspace, tag)
                        if failure == "patch":
                            self.assertIsInstance(caught.exception.__cause__, subprocess.CalledProcessError)
                        if failure not in ("server", "installer", "publish-missing"):
                            self.assertFalse(any(call[:2] == ["go", "build"] for call in calls))
                        if failure == "patch":
                            self.assertFalse(any(Path(call[-1]).name == "z.patch" for call in calls))
                        if failure == "test":
                            self.assertFalse(any(Path(call[-1]).name == "test_b.go" for call in calls))
                        if failure == "native":
                            self.assertNotIn("alpha:native-second", (root / "events").read_text())
                            self.assertFalse(any(call[0] == "node" for call in calls))
                        if failure == "vue":
                            self.assertEqual(list((workspace / "source/frontend/src").iterdir()), [])
                        for name in (build.artifact_name("linux", "amd64", TAG), build.artifact_name("linux", "amd64", TAG, installer=True)):
                            self.assertEqual((root / "dist/build/linux-amd64" / name).read_text(), "previous " + name)
                    except Exception:
                        output.seek(0)
                        print(output.read(), file=sys.stderr)
                        raise

        for failure in ("partial-copy", "publish-rename"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                root, _ = self.fixture(directory)
                prepared = directory / "prepared"
                prepared.mkdir()
                (prepared / "new-program").write_text("new output")
                copytree, rename = shutil.copytree, Path.rename

                def copy(source, destination, *args, **kwargs):
                    if failure == "partial-copy":
                        Path(destination).mkdir()
                        (Path(destination) / "partial").write_text("partial output")
                        raise OSError("Synthetic cross-filesystem copy failure")
                    return copytree(source, destination, *args, **kwargs)

                def move(source, destination):
                    if source.name == "candidate":
                        raise OSError("Synthetic publication rename failure")
                    return rename(source, destination)

                with patch.object(build.shutil, "copytree", copy), patch.object(Path, "rename", move):
                    with self.assertRaises(OSError):
                        build.publish_outputs(prepared, root / "dist/build")
                for name in (build.artifact_name("linux", "amd64", TAG), build.artifact_name("linux", "amd64", TAG, installer=True)):
                    self.assertEqual((root / "dist/build/linux-amd64" / name).read_text(), "previous " + name)

    def test_uninitialized_submodule(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, _ = self.fixture(Path(temporary))
            shutil.rmtree(root / "plugins/alpha/.git")
            with self.assertRaises(RuntimeError):
                build.discover_plugins(root)

    def test_require_zstd(self):
        with patch.object(build.subprocess, "run", side_effect=FileNotFoundError("zstd")):
            with self.assertRaises(RuntimeError):
                build.require_zstd()

        for case, completed in (
            ("nonzero", subprocess.CompletedProcess(["zstd", "--version"], 1, "", "failed")),
            ("unparseable", subprocess.CompletedProcess(["zstd", "--version"], 0, "zstd unknown\n", "")),
            ("too-old", subprocess.CompletedProcess(["zstd", "--version"], 0, "*** Zstandard CLI (64-bit) v1.4.9 ***\n", "")),
        ):
            with self.subTest(case=case), patch.object(build.subprocess, "run", return_value=completed):
                with self.assertRaises(RuntimeError):
                    build.require_zstd()

        for stdout, expected in (
            ("*** Zstandard CLI (64-bit) v1.5.0 ***\n", (1, 5, 0)),
            ("*** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***\n", (1, 6, 0)),
        ):
            completed = subprocess.CompletedProcess(["zstd", "--version"], 0, stdout, "")
            with self.subTest(expected=expected), patch.object(build.subprocess, "run", return_value=completed):
                self.assertEqual(build.require_zstd(), expected)

    def test_prepare_installer_pins_zstd_module(self):
        valid_cases = (
            (
                "block-with-other-directives",
                (
                    "module fixture\n\ngo 1.27.0\n\n"
                    "replace (\n\tgithub.com/klauspost/compress => ./local\n)\n"
                    "exclude (\n\tgithub.com/klauspost/compress v1.0.0\n)\n"
                    "// require github.com/klauspost/compress v1.1.0\n"
                    "require (\n\tgithub.com/klauspost/compress v1.20.2 // indirect\n)\n"
                ),
            ),
            (
                "single-line",
                "module fixture\n\ngo 1.27.0\n\nrequire github.com/klauspost/compress v1.20.2\n",
            ),
        )
        for case, go_mod in valid_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                root, seed = self.fixture(directory)
                (seed / "backend/go.mod").write_text(go_mod)
                workspace = directory / "workspace"
                workspace.mkdir()
                calls = []
                empty_list = subprocess.CompletedProcess(["go", "list"], 0, "", "")
                with (
                    patch.object(build, "run", side_effect=lambda argv, cwd, env=None: calls.append(list(map(str, argv)))),
                    patch.object(build.subprocess, "run", return_value=empty_list),
                ):
                    build.prepare_installer(workspace, seed, root, [], build.build_environment(TAG))
                self.assertEqual(calls[0], ["go", "get", build.PTERM, f"{build.ZSTD_MODULE}@v1.20.2"])
                self.assertEqual(calls[1], ["go", "mod", "tidy"])

        missing_cases = (
            ("absent", "module fixture\n\ngo 1.27.0\n"),
            ("only-commented", "module fixture\n\ngo 1.27.0\n// require github.com/klauspost/compress v1.20.2\n"),
            ("only-replace", "module fixture\n\ngo 1.27.0\nreplace (\n\tgithub.com/klauspost/compress => ./local\n)\n"),
        )
        for case, go_mod in missing_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                root, seed = self.fixture(directory)
                (seed / "backend/go.mod").write_text(go_mod)
                workspace = directory / "workspace"
                workspace.mkdir()
                with self.assertRaises(RuntimeError):
                    build.prepare_installer(workspace, seed, root, [], build.build_environment(TAG))

    def test_embed_payloads_caching_determinism_and_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            workspace = directory / "workspace"
            staging = workspace / "installer"
            binaries = workspace / "binaries"
            staging.mkdir(parents=True)
            binaries.mkdir(parents=True)
            shared = (b"sub2api-shared-segment-" * 2048)
            linux_data = b"ELF-HDR" + shared + b"-linux-arm64"
            darwin_data = b"MACHO-HDR" + shared + b"-darwin-arm64"
            linux_bin = binaries / build.artifact_name("linux", "arm64", TAG)
            darwin_bin = binaries / build.artifact_name("darwin", "arm64", TAG)
            linux_bin.write_bytes(linux_data)
            darwin_bin.write_bytes(darwin_data)

            real_run = build.run
            zstd_calls = []

            def record_run(argv, cwd, env=None):
                args = list(map(str, argv))
                if args[0] == "zstd":
                    zstd_calls.append(args)
                real_run(argv, cwd, env)

            with patch.object(build, "run", record_run):
                build.embed_payloads(workspace, staging, TAG, ("darwin-arm64", "linux-arm64"))
                self.assertEqual(
                    sorted(path.name for path in (staging / "payloads").iterdir()),
                    ["darwin-arm64.patch.zst", "linux-arm64.zst"],
                )
                first_linux = (staging / "payloads/linux-arm64.zst").read_bytes()
                first_patch = (staging / "payloads/darwin-arm64.patch.zst").read_bytes()
                self.assertEqual(first_linux[:4], b"\x28\xb5\x2f\xfd")
                self.assertEqual(first_patch[:4], b"\x28\xb5\x2f\xfd")
                self.assertEqual(len(zstd_calls), 2)

                # Cache reuse: requesting linux-arm64 again does not re-run zstd and clears stale patch files.
                build.embed_payloads(workspace, staging, TAG, ("linux-arm64",))
                self.assertEqual(sorted(path.name for path in (staging / "payloads").iterdir()), ["linux-arm64.zst"])
                self.assertEqual(len(zstd_calls), 2)

                # Determinism and round-trip integrity after clearing cache.
                shutil.rmtree(workspace / "payloads")
                build.embed_payloads(workspace, staging, TAG, ("darwin-arm64", "linux-arm64"))
                self.assertEqual(len(zstd_calls), 4)
                self.assertEqual((staging / "payloads/linux-arm64.zst").read_bytes(), first_linux)
                self.assertEqual((staging / "payloads/darwin-arm64.patch.zst").read_bytes(), first_patch)

                decoded_linux = directory / "decoded-linux"
                decoded_darwin = directory / "decoded-darwin"
                subprocess.run(
                    ["zstd", "-d", "-q", "-f", "-o", str(decoded_linux), str(staging / "payloads/linux-arm64.zst")],
                    check=True,
                )
                subprocess.run(
                    [
                        "zstd", "-d", "-q", "-f", f"--patch-from={decoded_linux}",
                        "-o", str(decoded_darwin), str(staging / "payloads/darwin-arm64.patch.zst"),
                    ],
                    check=True,
                )
                self.assertEqual(decoded_linux.read_bytes(), linux_data)
                self.assertEqual(decoded_darwin.read_bytes(), darwin_data)

                with self.assertRaises(RuntimeError):
                    build.embed_payloads(workspace, staging, TAG, ("darwin-arm64",))


if __name__ == "__main__":
    unittest.main()
