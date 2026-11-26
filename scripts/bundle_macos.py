"""Build and verify a relocatable macOS app, using only stdlib build tooling.

Run via `npm --prefix apps/desktop run bundle:mac -- --debug`.
Build tools are needed on the build host only, never on the destination Mac.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "apps/desktop"
TAURI = DESKTOP / "src-tauri"
WORKER = ROOT / "workers/transcription_worker"
CACHE = ROOT / ".build/macos"
RUNTIME = TAURI / "bundled/runtime"
PYTHON_VERSION = "3.12.13"
MINIMUM_MACOS = "26.2"  # The locked mlx wheel requires macOS 26.2.
SOURCES = {
    "ffmpeg-8.0.1.tar.xz": (
        "https://ffmpeg.org/releases/ffmpeg-8.0.1.tar.xz",
        "05ee0b03119b45c0bdb4df654b96802e909e0a752f72e4fe3794f487229e5a41",
    ),
    "opus-1.5.2.tar.gz": (
        "https://downloads.xiph.org/releases/opus/opus-1.5.2.tar.gz",
        "65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1",
    ),
}


def run(arguments, *, cwd=None, env=None, capture=False, log=None):
    if log:
        with log.open("a") as output:
            result = subprocess.run(
                arguments, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError(f"Command failed: {arguments!r}. See {log}")
        return ""
    result = subprocess.run(
        arguments,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout if capture else ""


def download(name):
    url, expected = SOURCES[name]
    destination = CACHE / "sources" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print(f"Downloading {name}", flush=True)
        temporary = destination.with_suffix(".download")
        # Use macOS's trust store even when build-host Python has no CA bundle.
        run(
            [
                "/usr/bin/curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--silent",
                "--show-error",
                "--output",
                str(temporary),
                url,
            ]
        )
        temporary.replace(destination)
    with destination.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise RuntimeError(
                f"Checksum mismatch: {destination}. Remove it and retry."
            )
    return destination


def build_media():
    """Compile LGPL FFmpeg and BSD Opus; disable all host library autodetection."""
    directory = CACHE / "ffmpeg-8.0.1-opus-1.5.2-arm64-v1"
    prefix = directory / "install"
    if (prefix / "bin/ffprobe").exists():
        return prefix
    directory.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        with tarfile.open(download(name)) as archive:
            archive.extractall(directory, filter="data")
    env = {
        **os.environ,
        "MACOSX_DEPLOYMENT_TARGET": "14.0",
        "CC": "/usr/bin/clang",
        "CFLAGS": "-mmacosx-version-min=14.0",
        "LDFLAGS": "-mmacosx-version-min=14.0",
    }
    jobs = str(min(os.cpu_count() or 2, 8))
    log = directory / "build.log"
    print(f"Building static Opus and FFmpeg ({jobs} jobs). Log: {log}", flush=True)
    opus = directory / "opus-1.5.2"
    run(
        [
            "./configure",
            f"--prefix={prefix}",
            "--disable-shared",
            "--enable-static",
            "--disable-doc",
            "--disable-extra-programs",
        ],
        cwd=opus,
        env=env,
        log=log,
    )
    run(["make", "-j", jobs], cwd=opus, env=env, log=log)
    run(["make", "install"], cwd=opus, env=env, log=log)
    env["PKG_CONFIG_PATH"] = str(prefix / "lib/pkgconfig")
    ffmpeg = directory / "ffmpeg-8.0.1"
    run(
        [
            "./configure",
            f"--prefix={prefix}",
            "--cc=/usr/bin/clang",
            "--disable-autodetect",
            "--disable-shared",
            "--enable-static",
            "--disable-doc",
            "--disable-debug",
            "--disable-network",
            "--disable-programs",
            "--enable-ffmpeg",
            "--enable-ffprobe",
            "--enable-libopus",
            "--disable-x86asm",
            "--extra-cflags=-mmacosx-version-min=14.0",
            "--extra-ldflags=-mmacosx-version-min=14.0",
        ],
        cwd=ffmpeg,
        env=env,
        log=log,
    )
    run(["make", "-j", jobs], cwd=ffmpeg, env=env, log=log)
    # Install FFmpeg last: ffprobe acts as the completed-build marker.
    run(["make", "install"], cwd=ffmpeg, env=env, log=log)
    return prefix


def fingerprint():
    digest = hashlib.sha256()
    files = [Path(__file__), WORKER / "pyproject.toml", WORKER / "uv.lock"]
    files += sorted((WORKER / "src").rglob("*.py"))
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_env(runtime):
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "PYTHONHOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
        }
    }
    env.update(
        PATH=f"{runtime}/bin:{runtime}/python/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        NOTEIT_BUNDLED="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def macho_files(directory):
    magic = {
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    }
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as file:
                if file.read(4) in magic:
                    yield path


def audit(runtime):
    """Reject links to Homebrew/build-host files and incompatible OS requirements."""
    root = runtime.resolve()
    for path in runtime.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            raise RuntimeError(f"Symlink escapes the runtime: {path}")
    count = 0
    for path in macho_files(runtime):
        count += 1
        libraries = run(
            ["/usr/bin/otool", "-arch", "arm64", "-L", str(path)], capture=True
        )
        for line in libraries.splitlines()[1:]:
            if not line.startswith("\t"):
                continue
            library = line.strip().split(" (", 1)[0]
            if library.startswith("/") and not library.startswith(
                ("/usr/lib/", "/System/Library/")
            ):
                # A dylib's own LC_ID_DYLIB is not a load dependency.
                identity = run(["/usr/bin/otool", "-D", str(path)], capture=True)
                if library not in [line.strip() for line in identity.splitlines()[1:]]:
                    raise RuntimeError(f"External library in {path}: {library}")
        commands = run(
            ["/usr/bin/otool", "-arch", "arm64", "-l", str(path)], capture=True
        )
        for search in re.findall(
            r"cmd LC_RPATH\s+cmdsize \d+\s+path (.+?) \(offset", commands
        ):
            if search.startswith("/") and not search.startswith(
                ("/usr/lib/", "/System/Library/")
            ):
                raise RuntimeError(f"External library search path in {path}: {search}")
        versions = re.findall(r"\bminos (\d+\.\d+(?:\.\d+)?)", commands)
        versions += re.findall(
            r"cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version (\d+\.\d+(?:\.\d+)?)",
            commands,
        )
        minimum = tuple(map(int, MINIMUM_MACOS.split("."))) + (0,)
        for version in versions:
            value = tuple(map(int, version.split(".")))
            value += (0,) * (3 - len(value))
            if value > minimum:
                raise RuntimeError(f"{path} needs macOS {version} > {MINIMUM_MACOS}")
    print(
        f"Audited {count} native binaries: no external runtime dependencies.",
        flush=True,
    )


def remove_build_rpaths(runtime):
    # Some upstream wheels retain unused paths from their CI build machines.
    # All non-system libraries must resolve relative to the packaged wheel.
    for path in macho_files(runtime):
        commands = run(["/usr/bin/otool", "-l", str(path)], capture=True)
        searches = set(
            re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.+?) \(offset", commands)
        )
        changed = False
        for search in searches:
            if search.startswith("/") and not search.startswith(
                ("/usr/lib/", "/System/Library/")
            ):
                run(["/usr/bin/install_name_tool", "-delete_rpath", search, str(path)])
                changed = True
        if changed:
            run(["/usr/bin/codesign", "--force", "--sign", "-", str(path)])


def link_ffmpeg_libraries(runtime):
    # PyAV already ships the FFmpeg 8 shared libraries. Link TorchCodec directly
    # to those files: the Tauri resource copier dereferences symlink aliases,
    # which would otherwise break the libraries' @loader_path dependencies.
    library_dir = runtime / "python/lib"
    av_libraries = library_dir / "python3.12/site-packages/av/.dylibs"
    libraries = {}
    for source in av_libraries.glob("*.dylib"):
        match = re.fullmatch(
            r"(lib(?:avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample))"
            r"\.(\d+)\.\d+\.\d+\.dylib",
            source.name,
        )
        if match:
            libraries[f"@rpath/{match[1]}.{match[2]}.dylib"] = source
    if len(libraries) != 7:
        raise RuntimeError(f"Incomplete FFmpeg shared libraries in {av_libraries}")
    for path in (library_dir / "python3.12/site-packages/torchcodec").iterdir():
        if path.suffix not in {".so", ".dylib"}:
            continue
        dependencies = run(["/usr/bin/otool", "-L", str(path)], capture=True)
        changed = False
        for name, source in libraries.items():
            if f"\t{name} " in dependencies:
                relative = os.path.relpath(source, path.parent)
                run(
                    [
                        "/usr/bin/install_name_tool",
                        "-change",
                        name,
                        f"@loader_path/{relative}",
                        str(path),
                    ]
                )
                changed = True
        if changed:
            run(["/usr/bin/codesign", "--force", "--sign", "-", str(path)])


def prepare():
    stamp = fingerprint()
    manifest = RUNTIME / "manifest.json"
    if (
        manifest.exists()
        and json.loads(manifest.read_text()).get("fingerprint") == stamp
    ):
        print("Bundled runtime is up to date.", flush=True)
        return
    media = build_media()
    staging = CACHE / "staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    runtime = staging / "runtime"
    print("Preparing standalone Python and all desktop dependencies.", flush=True)
    python_store = CACHE / "python"
    run(
        [
            "uv",
            "python",
            "install",
            PYTHON_VERSION,
            "--install-dir",
            str(python_store),
            "--no-bin",
        ]
    )
    interpreters = list(
        python_store.glob(f"cpython-{PYTHON_VERSION}-macos-aarch64-none")
    )
    if len(interpreters) != 1:
        raise RuntimeError(f"Standalone Python not found in {python_store}")
    shutil.copytree(interpreters[0], runtime / "python", symlinks=True)
    python = runtime / "python/bin/python3.12"
    requirements = staging / "requirements.txt"
    run(
        [
            "uv",
            "export",
            "--frozen",
            "--directory",
            str(WORKER),
            "--no-dev",
            "--extra",
            "desktop",
            "--no-emit-project",
            "--output-file",
            str(requirements),
        ],
        capture=True,
    )
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--system",
            "--break-system-packages",
            "--require-hashes",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--link-mode",
            "copy",
            "-r",
            str(requirements),
        ]
    )
    wheels = staging / "wheels"
    run(["uv", "build", "--wheel", "--out-dir", str(wheels)], cwd=WORKER)
    run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--system",
            "--break-system-packages",
            "--no-deps",
            "--link-mode",
            "copy",
            str(next(wheels.glob("*.whl"))),
        ]
    )
    (runtime / "bin").mkdir()
    for name in ("ffmpeg", "ffprobe"):
        shutil.copy2(media / "bin" / name, runtime / "bin" / name)
    notices = runtime / "notices"
    notices.mkdir()
    # Include exact upstream sources and their license files for the static builds.
    for name in SOURCES:
        shutil.copy2(download(name), notices / name)
    shutil.copy2(media.parent / "ffmpeg-8.0.1/COPYING.LGPLv2.1", notices)
    shutil.copy2(media.parent / "opus-1.5.2/COPYING", notices / "OPUS-COPYING")
    shutil.copy2(requirements, notices / "python-requirements.txt")
    shutil.copy2(WORKER / "uv.lock", notices / "uv.lock")
    (runtime / "manifest.json").write_text(
        json.dumps(
            {
                "fingerprint": stamp,
                "python": PYTHON_VERSION,
                "architecture": "arm64",
                "minimum_macos": MINIMUM_MACOS,
                "extras": ["cpu", "mac-gpu", "diarization"],
                "models": "download-on-first-use",
                "media_sources": SOURCES,
            },
            indent=2,
        )
        + "\n"
    )
    link_ffmpeg_libraries(runtime)
    remove_build_rpaths(runtime)
    audit(runtime)
    # Remove build-host shebangs from console entry points. Launch using -m.
    # Only the interpreter and its relative aliases are needed at runtime.
    for path in (runtime / "python/bin").iterdir():
        if not path.name.startswith("python"):
            path.unlink()
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(RUNTIME, ignore_errors=True)
    runtime.replace(RUNTIME)
    verify_runtime(RUNTIME)


def verify_runtime(runtime):
    """Exercise imports, native CPU/Metal execution, decoding and child processes."""
    python = runtime / "python/bin/python3.12"
    env = runtime_env(runtime)
    code = """
import importlib, json, pathlib, subprocess, sys, tempfile, wave
for name in ("transcription_worker.frontend", "faster_whisper", "mlx_whisper",
             "torch", "torchaudio", "torchcodec", "pyannote.audio", "keyring.backends.macOS"):
    importlib.import_module(name)
import torch, mlx.core as mx, ctranslate2
assert (torch.ones(2) + 1).tolist() == [2., 2.]
assert mx.sum(mx.array([1, 2])).item() == 3
assert "int8" in ctranslate2.get_supported_compute_types("cpu")
from transcription_worker.backends import compress_for_upload
from pydub import AudioSegment
with tempfile.TemporaryDirectory() as folder:
    source = pathlib.Path(folder) / "input.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(2); audio.setsampwidth(2); audio.setframerate(48000)
        audio.writeframes(b"\\x00" * 48000 * 4)
    compressed = pathlib.Path(folder) / "audio.ogg"
    compress_for_upload(source, compressed)
    assert compressed.read_bytes().startswith(b"OggS")
    decoded = AudioSegment.from_file(compressed)
    assert decoded.channels == 1 and len(decoded) >= 990
    from torchcodec.decoders import AudioDecoder
    assert AudioDecoder(str(compressed)).get_all_samples().data.shape[0] == 1
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(compressed)]))
    assert info["streams"][0]["codec_name"] == "opus"
assert subprocess.check_output([sys.executable, "-I", "-c",
    "import transcription_worker.local_process; print('ok')"], text=True).strip() == "ok"
print("Standalone imports, CPU/Metal execution and WAV/Opus decoding passed.")
"""
    run([str(python), "-I", "-c", code], cwd=runtime, env=env)
    # Never touch the user's service, settings, Keychain or job history.
    with tempfile.TemporaryDirectory(prefix="noteit-bundle-check-") as directory:
        env["NOTEIT_DATA_DIR"] = directory
        endpoint = json.loads(
            run(
                [str(python), "-I", "-m", "transcription_worker.frontend", "ensure"],
                cwd=runtime,
                env=env,
                capture=True,
            )
        )
        try:
            run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import httpx,sys; "
                    "r=httpx.get(sys.argv[1]+'/models',headers={'Authorization': "
                    "'Bearer '+sys.argv[2]}); r.raise_for_status(); "
                    "assert r.json()['whisper_models']; print('Bundled service startup passed.')",
                    endpoint["url"],
                    endpoint["token"],
                ],
                cwd=runtime,
                env=env,
            )
        finally:
            run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import httpx,sys,time,pathlib; "
                    "httpx.post(sys.argv[1]+'/shutdown',headers={'Authorization': "
                    "'Bearer '+sys.argv[2]}).raise_for_status(); "
                    "p=pathlib.Path(sys.argv[3])/'endpoint.json'; "
                    "exec('for _ in range(100):\\n if not p.exists(): break\\n time.sleep(.1)'); "
                    "assert not p.exists()",
                    endpoint["url"],
                    endpoint["token"],
                    directory,
                ],
                cwd=runtime,
                env=env,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--verify", type=Path, metavar="APP")
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("The full desktop bundle currently targets Apple Silicon macOS.")
    if args.verify:
        runtime = args.verify.resolve() / "Contents/Resources/runtime"
        audit(runtime)
        verify_runtime(runtime)
        return
    if not args.skip_prepare:
        prepare()
    if args.prepare_only:
        return
    command = [
        "npm",
        "run",
        "tauri",
        "--",
        "build",
        "--bundles",
        "app",
        "--config",
        "src-tauri/tauri.bundle.conf.json",
    ]
    if args.debug:
        command.append("--debug")
    run(command, cwd=DESKTOP)
    app = (
        TAURI
        / "target"
        / ("debug" if args.debug else "release")
        / "bundle/macos/noteit.app"
    )
    # Sign nested native code first, then the outer bundle. No Apple account is
    # required for a local ad-hoc signature. Public distribution needs notarization.
    print("Signing bundled native code.", flush=True)
    for path in macho_files(app):
        run(["/usr/bin/codesign", "--force", "--sign", "-", str(path)], capture=True)
    run(["/usr/bin/codesign", "--force", "--sign", "-", str(app)])
    run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)])
    # Rename a copy outside the repo to expose absolute-path dependencies.
    with tempfile.TemporaryDirectory(prefix="noteit relocated ") as directory:
        relocated = Path(directory) / "Copied noteit.app"
        run(["/usr/bin/ditto", str(app), str(relocated)])
        audit(relocated / "Contents/Resources/runtime")
        verify_runtime(relocated / "Contents/Resources/runtime")
    print(f"Verified standalone app: {app}", flush=True)


if __name__ == "__main__":
    main()
