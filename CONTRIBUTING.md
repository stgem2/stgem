# Contributing to stgem

Follow these steps to contribute code to stgem.

## Step 1. Open an issue and a draft pull request

Before making any changes, we recommend opening an issue (if one doesn't already
exist) and discussing your proposed changes. This way, we can give you feedback
and validate the proposed changes.

If the changes are minor (a simple bug fix or a documentation fix), feel free to
open a pull request without discussion.

1. Select the [GitHub issue](https://github.com/stgem2/stgem/issues) that you plan to work on. If there is no issue,
   create one.
2. Comment on the issue that you are working on it (maintainers can assign it to you).
3. Fork the repository, create a branch for the issue and open a draft pull request. You can do that even before you
   start coding.

## Step 2. Make code changes

To make code changes, you need a development environment in which you can run the tests. This is covered in
[Setting up a development environment](#setting-up-a-development-environment) below.

4. Work on your issue. Commit often and write descriptive commit messages. You should commit at least at the end of
   each working day, even if the code is not complete. This way you get constant feedback on your work.
5. If you have questions or comments, write them on the GitHub issue page. This way you get a detailed written answer.
6. Always document your code and write automated tests. The tests in the top-level `tests` folder run automatically in
   continuous integration (GitHub Actions). You can see the results in the checks of your pull request and in the
   repository's Actions tab. See [Running tests](#running-tests) for which tests run on a pull request.
7. Watch for changes in the main branch, especially if you work on the same branch for many days. Merge updates from
   main into your branch often. This makes the final integration easier.

## Step 3. Mark the pull request as ready

8. Once your work is ready, mark the pull request as `Ready for review`.

A reviewer will review the pull request and comment on it. There may be several rounds of comments and code changes
before the reviewer approves the pull request.

## Step 4. Merge into main

Once the pull request is approved, the reviewer takes care of the merge.

# Setting up a development environment

You need the following tools:

1. [git](https://git-scm.com/) to manage the code repository.
2. [Python](https://www.python.org/) 3.11 or 3.12. stgem depends on PyTorch 2.2, which has no packages for Python 3.13
   or later.

Check that both are installed:

```shell
git --version
python3 --version
```

Clone your fork of the repository and go to the cloned directory:

```shell
git clone your_repository_address
cd stgem
```

A [Python virtual environment](https://docs.python.org/3/tutorial/venv.html) (venv) keeps the project's dependencies
apart from the rest of your system, which avoids unexpected dependency or version conflicts. We highly recommend using
one. Create a venv named `venv`:

```shell
python3 -m venv venv
```

Activate the venv. You need to activate it every time you open a new shell, and you should always run the tests with
it activated.

```shell
source venv/bin/activate     # Linux or macOS
venv\Scripts\activate.bat    # Windows
```

With the venv activated, install the dependencies and stgem itself in editable mode:

```shell
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` also installs the test tools (pytest and pytest-xdist) and the tools for building the documentation
and running the Jupyter notebooks. If you only need to run the tests, `pip install -e . pytest pytest-xdist` is enough;
this is what continuous integration does.

Optional packages:

- `matlabengine` is required to test MATLAB models and scripts. See [INSTALLATION.md](INSTALLATION.md).

## Running tests

Run the whole suite in parallel from the repository root:

```shell
./run-tests.sh
```

`run-tests.sh` is a shell script. On Windows, run `pytest -n auto` instead.

The tests under `tests/` mirror the `stgem` package:

| Folder | What it tests |
|---|---|
| `tests/core` | features, limits, RNG, search space, SUT wrappers, resume, checkpoints |
| `tests/monitor` | STL parsing and robustness |
| `tests/system` | SUT adapters (FMU, Gym) |
| `tests/testgenerator` | the generator models on their own (OGAN, WOGAN, diffusion, Bayesian optimization, random, LLM clients) |
| `tests/testsuitegenerator` | end-to-end runs per method; `gllmpro/` holds the LLM benchmarks |
| `tests/task` | the high-level API (`falsify`, `generate_critical_tests`, offline generation) |
| `tests/examples` | demo scenarios |

Shared fixtures live in `tests/conftest.py`. Use markers and paths to run a subset:

```shell
./run-tests.sh -m "not slow"            # quick check, a few seconds
./run-tests.sh -m "not benchmark"       # everything except the long benchmarks
./run-tests.sh tests/monitor            # one area
./run-tests.sh -n 0 tests/monitor/test_stl.py   # one file, serially
```

The markers are:

- `slow`: the test takes more than ~10 s (model training, long falsification runs).
- `benchmark`: a long benchmark run rather than a unit test.
- `needs_models`: the test needs the `archcomp24models` repository cloned as `models/` in the repository root. These
  tests are skipped when it is missing.

Continuous integration runs only the quick tests (`-m "not slow"`) on pushes and pull requests. The full suite runs
every night and when started by hand from the Actions tab. If your change affects code covered by slow tests, run them
locally before marking your pull request as ready.

# Reporting errors

If you want to report an error, please make sure that your report contains the following information:

1. Where to find your code, for example a link to a GitHub commit page.
2. The command that you are running from your shell. If the error seems to be related to missing files or modules or
   module import errors, report the directory from where you are running that command and your `PYTHONPATH`
   environment variable.
3. The error stack trace and/or relevant program output. Use a format that is easy to read. In Markdown you can use
   triple backticks for code blocks.

This information helps us reproduce the error and fix it.
