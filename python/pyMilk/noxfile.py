import os, sys
import pathlib
import re
import subprocess
import nox
import shutil

nox.options.error_on_missing_interpreters = False
nox.options.reuse_existing_virtualenvs = True
# Prefer uv; fall back to virtualenv (pip) when uv is not installed
VENV_BACKEND = "uv|virtualenv"

# pyMilk's sessions test the BUNDLED engine without any milk install (M-1);
# milk's own sessions (python/noxfile.py) test SYSTEM.
os.environ["PYMILK_ENGINE"] = "BUNDLED"
os.environ.pop("MILK_INSTALLDIR", None)


def install_cupy_if_cuda(session: nox.Session) -> None:
    """Install the cupy wheel matching nvcc if the installed pyMilk has CUDA; set CUDA_PATH."""
    # Not from the project dir: its pyMilk/ would shadow the install.
    with session.chdir(session.create_tmp()):
        out = session.run(
            "python",
            "-c",
            "from pyMilk.interfacing.shm import IMAGESTREAMIO_HAVE_CUDA as c; print(int(c))",
            silent=True,
        )
    if not out or out.strip() != "1":
        return
    nvcc = shutil.which("nvcc")
    version = (
        subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
        if nvcc
        else ""
    )
    # e.g. "Cuda compilation tools, release 12.2, V12.2.140"
    m = re.search(r"release (\d+)", version)
    session.install(f"cupy-cuda{m[1]}x" if m else "cupy")
    if nvcc:
        # nvcc lives at $CUDA_ROOT/bin/nvcc
        session.env.setdefault("CUDA_PATH", str(pathlib.Path(nvcc).parents[1]))


"""
I am investigating nox as an option to run the (some) tests with multiple "installation modes"
In particular, with the dependency on libImageStreamIO.so and the building of the python
modules with nanobind, and combining between editable and non-editable installs,
comprehending _what_ exactly happens is tricky.

Nox should allow making virgin python environments, installing one way or another, and
running the test suite.

The functions below test for editable/non-editable install
and whether the tests are run from pyMilk dir or externally. This matters due to PYTHONPATH resolution.
"""


@nox.session(venv_backend=VENV_BACKEND)
def tests_not_installed_inner(session: nox.Session):
    """
    NOT INSTALLED, ie no pip install; test from inside the project root.
    INNER testing, ie we run pytest while PWD is $PYMILK_ROOT (milk/python/pyMilk/)
    ACTUALLY THAT CANNOT WORK, due to the uncompiled nanobind extensions (ImageStreamIOWrap / FpsWrap / ProcessInfoWrap) which get compiled on install.
    """
    ...


@nox.session(venv_backend=VENV_BACKEND)
def tests_editable_inner_outer(session: nox.Session):
    """
    EDITABLE installation, ie `pip install -e .`; test from inside the project root.

    INNER testing, ie we run pytest while PWD is $PYMILK_ROOT (milk/python/pyMilk/)
    OUTER testing, ie we run pytest while PWD is NOT $PYMILK_ROOT; here's its /tmp/nox

    We do both to ensure package name shadowing when running in the directory is not an issue.
    """

    session.install("pytest", "pyright")
    session.install("-e", ".")

    install_cupy_if_cuda(session)

    # Run tests from inside the project root
    session.run("pytest")

    # Run tests from outside the project root
    project_dir = os.path.abspath(os.getcwd())
    os.makedirs("/tmp/pytest_workspace", exist_ok=True)

    # This gymnastics of making "tests" importable has been rendered necessary
    # When switching pytest multiprocessing from fork to spawn
    # (as otherwise necessary for CUDA)
    tmp_dir = session.create_tmp()
    session.chdir(tmp_dir)
    session.run(
        "rsync",
        "-a",
        "--delete",
        "--mkpath",
        project_dir + "/tests/",
        tmp_dir + "/tests/",
        external=True,
    )
    with session.chdir(tmp_dir):
        session.run("pytest", "-x", project_dir)
    shutil.rmtree(tmp_dir + "/tests")


@nox.session(venv_backend=VENV_BACKEND)
def tests_non_editable_inner_and_outer(session: nox.Session):
    """
    NON-EDITABLE installation, ie `pip install .`; run from both inside and outside the project root.
    IN and OUT testing
    """
    # session.run("./clean.sh", external=True)

    session.install("pytest")
    session.install(".")

    install_cupy_if_cuda(session)

    # Change cwd to something else...
    # Otherwise name collision with the source folder, rather than the install in the venv.
    project_dir = os.path.abspath(os.getcwd())

    tmp_dir = session.create_tmp()
    session.chdir(tmp_dir)
    session.run(
        "rsync",
        "-a",
        "--delete",
        "--mkpath",
        project_dir + "/tests/",
        tmp_dir + "/tests/",
        external=True,
    )
    with session.chdir(tmp_dir):
        session.run("pytest", project_dir)
    shutil.rmtree(tmp_dir + "/tests")


@nox.session(venv_backend=VENV_BACKEND, default=False)
def tests_run_coverage(session: nox.Session):
    print(os.path.abspath(os.getcwd()))
    session.run("./clean.sh", external=True)

    session.env["COVERAGE"] = "ON"
    session.install("nanobind", "setuptools", "coverage", "pytest")
    session.install(".")  # for dependencies only...

    session.run(*("python setup.py build_ext --inplace".split()))

    print(os.path.abspath(os.getcwd()))
    import shutil, glob, pathlib

    for file in glob.glob("./build/lib.*/pyMilk/*.so"):
        fname = pathlib.Path(file).name
        shutil.copyfile(file, f"pyMilk/{fname}")

    install_cupy_if_cuda(session)

    session.run("coverage", "run")
    session.run("coverage", "report")  # TODO where html??
    session.run("coverage", "html")  # TODO where html??

    os.makedirs("gcov_html", exist_ok=True)
    session.run(
        "gcovr",
        "-r",
        ".",
        "--exclude",
        ".*/nanobind/.*",
        "--exclude",
        ".*/pybind.*",
        "--html-details",
        "-o",
        "gcov_html/c_coverage.html",
    )
