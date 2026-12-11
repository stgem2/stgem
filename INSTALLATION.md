# Installing stgem

stgem needs Python 3.11 or 3.12: it depends on PyTorch 2.2, which has no packages for Python 3.13 or later. We
recommend installing stgem in a [virtual environment](https://docs.python.org/3/tutorial/venv.html):

```shell
python3 -m venv venv
source venv/bin/activate     # Linux or macOS
venv\Scripts\activate.bat    # Windows
```

If you plan to use MATLAB models, check which Python versions your MATLAB release supports before creating the virtual
environment (see [Installing MATLAB](#installing-matlab) below). Python 3.11 was tested with MATLAB R2024a in August
2025.

## Installing the PyPI package

Run `pip install stgem` to download and install stgem from the [PyPI repository](https://pypi.org/project/stgem/).

## Installing from source code

Clone the repository and install stgem in editable mode from the repository root:

```shell
git clone https://github.com/stgem2/stgem.git
cd stgem
pip install -r requirements.txt
pip install -e .
```

stgem is then available as the Python module `stgem`. `requirements.txt` also installs the tools for running the tests,
building the documentation and running the Jupyter notebooks. If you only need the library, `pip install -e .` is
enough. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up a development environment and run the tests.

# Installing MATLAB

stgem can run Simulink and MATLAB models through the MATLAB Engine API for Python. These steps are for Linux.

* You need a MATLAB license from [https://mathworks.com/products/get-matlab.html](https://mathworks.com/products/get-matlab.html).
  * You have to create a MathWorks account to get the license and to download MATLAB.
  * MATLAB R2024a has been verified to work correctly on the ARCH-COMP 2023 benchmarks.
* Download MATLAB for Linux and extract it.
  * Make sure the package `libpython3` is installed.
* Run `xhost +SI:localuser:root` and then `./install` as **root**. Without the `xhost` command the installer window may
  not open [0].
  * Remember to run `xhost -SI:localuser:root` after the installation to remove the root user's access to the X
    server.
* Follow the installer's instructions.
  * Install all Simulink packages.
  * Some benchmarks need additional toolboxes:
    * Control System Toolbox: F16 (ARCH-COMP 2023)
    * Deep Learning Toolbox: SC (ARCH-COMP 2023)
  * Select symbolic link creation.
* After the installation has completed, install the MATLAB Engine API for Python into the same Python environment as
  stgem. With the virtual environment activated, run:

  ```shell
  cd /usr/local/MATLAB/R2024a/extern/engines/python
  python -m pip install .
  ```

  `/usr/local/MATLAB/R2024a` is the default installation location; adjust it to your MATLAB version. If you run this
  step as a non-root user, you might need to (temporarily) give yourself write permission to the directory.
  * Alternatively, install the engine from PyPI with the version that matches your MATLAB release, for example
    `pip install "matlabengine==24.1.*"` for R2024a.
  * Older MATLAB releases use `python setup.py install` in the same directory instead.
* If everything installed correctly, running `import matlab.engine` in Python executes without errors.
* To check that the MATLAB license works, run the Jupyter notebook `demo/demo2.ipynb`.
* MATLAB support on Linux can be flaky. For example, running several MATLAB instances in parallel might lead to silent
  crashes.

[0] [https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window](https://mathworks.com/matlabcentral/answers/1464434-why-is-the-linux-matlab-install-script-not-opening-the-installer-window)
