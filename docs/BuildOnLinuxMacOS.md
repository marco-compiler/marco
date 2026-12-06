# Building on Linux / macOS
We provide here directions to install MARCO on Linux and macOS.
The commands for installing some packages are based on the `apt` package manager, but they can be easily adapted to others.

## Getting the sources
The LLVM project and the runtime libraries are tracked as git submodules within the `deps` folder.
Clone the repository and then fetch its submodules:

```bash
git clone https://github.com/marco-compiler/marco.git
cd marco
git submodule update --init --recursive
```

The last command must also be run whenever the submodules are updated (for example after a `git pull`).

## Requirements
### LLVM
MARCO has been though as a standalone project and thus does not live inside the LLVM repository.
This allows for faster configuration and build.
However, the LLVM infrastructures still needs to be installed within the host system.
More in detail, a customized version of LLVM is used to take advantage of the Clang driver library within MARCO.

In order to ease the process for newcomers, the instructions needed to build LLVM are reported here.

The build type is set to `Release` in order to allow for faster build and execution times, but it strongly suggested setting it to `Debug` when developing on MARCO.
The `LLVM_INSTALL_PATH` variable must be set to the desired installation path.
It is also suggested to use Ninja as Makefiles generator, and the `-DLLVM_PARALLEL_{COMPILE,LINK}_JOBS` variables to control the use of machine resources.
See the official LLVM CMake configuration [guide](https://llvm.org/docs/CMake.html) for further details.

The sources are the ones of the `deps/llvm-project` submodule, which is already set to the commit required by MARCO.

```bash
# Set the installation path.
LLVM_INSTALL_PATH=llvm_install_path

cd marco/deps/llvm-project
mkdir build && cd build

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=${LLVM_INSTALL_PATH} \
  -DLLVM_TARGETS_TO_BUILD="host" \
  -DLLVM_INSTALL_UTILS=True \
  -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;mlir" \
  ../llvm

cmake --build . --target install
```

### LIT
LLVM's LIT is used to run the regression tests.
It is available through `pip`, the Python's package manager.

```bash
sudo apt install python-pip
pip install lit
```

### Runtime libraries

The runtime libraries project provides the libraries to be linked while generating the simulation binary.
They are not strictly needed for building the compiler and, if not installed, the regression test suite of MARCO will
just skip the simulation tests.
Their sources are the ones of the `deps/marco-runtime` submodule, which is already set to the commit required by MARCO.
The instructions for the compilation and installation of the libraries can be found in
the [dedicated repository](https://github.com/marco-compiler/marco-runtime).

## Building and installing the compiler
With all the requirements set in place, the compiler can be now built through the following procedure.

To use the script shown below you have to set or replace the following environment variables:

| Name                 | Description                                                           |
|:---------------------|:----------------------------------------------------------------------|
| `MARCO_INSTALL_PATH` | Path to final installation directory of the compiler                  |
| `MARCO_RUNTIME_PATH` | Path to the installation directory of the runtime libraries           |
| `LLVM_INSTALL_PATH`  | Path to the installation of the adapted LLVM project (see LLVM above) |

Furthermore, the following CMake variables can optionally be used:

| Name                 | Description                                                 |
|:---------------------|:------------------------------------------------------------|
| `Python3_EXECUTABLE` | Path to the Python interpreter                              |
| `LLVM_EXTERNAL_LIT`  | Path to the executable LLVM Integrated Tester (`lit`)       |
| `MARCO_SANITIZER`    | The sanitizer to be used for the compiler (e.g., `address`) |

```bash
cd marco
mkdir build && cd build

# Set the installation path.
MARCO_INSTALL_PATH=marco_install_path

# Set the path of the runtime libraries.
# Remove the following line and the correspondent variable in the CMake invocation if the libraries have not been installed.
MARCO_RUNTIME_PATH=marco_runtime_install_path

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=${MARCO_INSTALL_PATH} \
  -DLLVM_PATH=${LLVM_INSTALL_PATH} \
  -DMARCO_RUNTIME_PATH=${RUNTIME_INSTALL_PATH} \
  ..

cmake --build .

# Run the unit tests.
cmake --build . --target test

# Run the regression tests.
cmake --build . --target check

# Install the compiler.
cmake --build . --target install
```
