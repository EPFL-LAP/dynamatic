# Setting up Dynamatic

There are currently two ways to setup and use Dynamatic

**1. Build From Source (Recommended)**  
We support building from source on Linux and on Windows (through [WSL](https://learn.microsoft.com/en-us/windows/wsl/install)). See our [Build instructions](#build-instructions) below. Ubuntu 24.04 LTS is officially supported; other apt-based distributions should work as well. Other distributions may also require cosmetic changes to the dependencies you have to install before running Dynamatic.

**2. Use the Provided Virtual Machine**  
We provide an [Ubuntu-based Virtual Machine](./VMSetup.md) (VM) that already has Dynamatic and our dataflow circuit visualizer set up. You can use it to simply follow the tutorial ([Using Dynamatic](../GettingStarted/Tutorials/Introduction/UsingDynamatic.md)) or as a starting point to use/[modify](../DeveloperGuide/IntroductoryMaterial/Tutorials/CreatingPasses/CreatingPassesTutorial.md) Dynamatic in general.  

### Build Instructions
The following instructions can be used to setup Dynamatic from source.  
> [!NOTE]
> If you intend to modify Dynamatic's source code and/or build the interactive dataflow circuit visualizer (recommended for circuit debugging), you can check our [advanced build instructions](../UserGuide/AdvancedBuild.md#3-building) to learn how to customize the build process to your needs.

**1. Install Dependencies Required by the Project**  
Most of our dependencies are provided as standard packages on most Linux distributions. Dynamatic needs a working C/C++ toolchain (compiler, linker), cmake and ninja for building the project, Python (3.6 or newer), GraphViz to work with .dot files, and standard command-line tools like git.

On `apt`-based Linux distributions:
```sh
apt-get update
apt-get install clang lld ccache cmake ninja-build python3 graphviz git curl gzip libreadline-dev libboost-all-dev 
```
Note that you may need super user privileges for any package installation. You can use **sudo** before entering the commands

`clang`, `lld`, and `ccache` are not strictly required but significantly speed up (re)builds. If you do not wish to install them, call the build script with the --disable-build-opt flag to prevent their usage.

Dynamatic utilizes Gurobi to optimize the circuit's performance. It is optional and Dynamatic will build properly without it but is useful for more optimized results. Refer to our [Advanced Build](../UserGuide/AdvancedBuild.md) page for guidance on [how to setup the Gurobi solver](../UserGuide/AdvancedBuild.md#1-gurobi).

> [!TIP]
> While this section helps you install the dependencies needed to get started with Dynamatic, you can find a list of dependencies used by Dynamatic in the [dependencies](../UserGuide/Dependencies.md) section for a better understanding of how the tool works.

Finally, Dynamatic uses [Modelsim](https://www.intel.com/content/www/us/en/software-kit/750666/modelsim-intel-fpgas-standard-edition-software-version-20-1-1.html) or [Questa](https://www.intel.com/content/www/us/en/software-kit/849791/questa-intel-fpgas-standard-edition-software-version-24-1.html) to run simulations.  
These are optional tools which you can see how to [install](../UserGuide/AdvancedBuild.md#6-modelsimquesta-installation) in the [Advanced Build](../UserGuide/AdvancedBuild.md#6-modelsimquesta-installation) page if you intend to use the simulator.  

> [!TIP]  
> Before moving on to the next step, refresh your environment variables in your current terminal to make sure that all newly installed tools are visible in your PATH. Alternatively, open a new terminal and proceed to cloning the project.

**2. Cloning the Project and Its Submodules**  
Dynamatic depends on [LLVM/MLIR](https://github.com/llvm/llvm-project) and [CIRCT](https://github.com/llvm/circt). Both are git submodules: separate repositories that git downloads into Dynamatic's folder. Clone Dynamatic, then download its submodules:  
```sh
git clone https://github.com/EPFL-LAP/dynamatic.git
git -C dynamatic submodule update --init --depth 1
```
This creates a `dynamatic` folder in your current working directory. `--depth 1` makes git download only the commit of each submodule that Dynamatic uses, without its history.

> [!NOTE]
> Do not clone with `--recurse-submodules`. It would also download an additional copy of LLVM, inside CIRCT, which Dynamatic does not use.

**3. Build the Project**  

Run the build script from the directory created by the clone command (see the [advanced build](../UserGuide/AdvancedBuild.md#3-building) instructions for details on how to customize the build process).
```sh
cd dynamatic
chmod +x ./build.sh
./build.sh --release
```

**Using prebuilt LLVM.** The commands above might take quite some time to finish since we need to build LLVM. Alternatively, the `build.sh` script can download a prebuilt LLVM and link Dynamatic against that instead. The prebuilt LLVM is always built in Release mode with assertions enabled, whether Dynamatic itself is built in Debug or Release mode. If this is preferred, you could run the following command:

```sh
./build.sh --release --use-prebuilt-llvm
```

> [!NOTE]  
> You need at least 6GB of free disk space for Dynamatic (if you enable the `--use-prebuilt-llvm` option).
> If you need to build `llvm-project` from scratch, you will need at least 50GB
> of free disk space and 16GB+ of RAM.

**4. Run the Dynamatic Testsuite**  
To confirm that you have successfully compiled Dynamatic and to test its functionality, you can run Dynamatic's testsuite from the top-level `build` folder using `ninja`.
```sh
# From the "dynamatic" folder created by the clone command
cd build
ninja check-dynamatic
```

You can now launch the Dynamatic front-end from Dynamatic's top level directory using:
```sh
./bin/dynamatic
```

**5. Generate the Vivado Floating-Point IP Cores (Only for Circuits with Floating-Point Units)**  
Dynamatic uses Vivado's floating-point units by default. They are proprietary, so Dynamatic does not ship them: the build does **not** generate them. To simulate circuits with floating-point units, you **must** run the following script once, with the path of your Vivado installation, after building Dynamatic. The commands of Modelsim/Questa must be in your PATH:
```sh
tools/backend/vivado-ip/generate-ip-cores.sh /path/to/vivado/Vivado/2024.2
```
See the [Advanced Build](../UserGuide/AdvancedBuild.md#7-vivado-floating-point-ip-cores) page for details. Without Vivado, use FloPoCo's floating-point units instead (`set-fp-units-generator flopoco`), which need no setup.

With Dynamatic correctly installed, you can browse the [using dynamatic](../GettingStarted/Tutorials/Introduction/Introduction.md) tutorial to learn how to use the basic commands and features in Dynamatic to convert your C code into RTL.  
You can also explore the [Advanced build](../UserGuide/AdvancedBuild.md) options.

[Go to top of the page](#setting-up-dynamatic)
