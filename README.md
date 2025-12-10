# [WORK IN PROGRESS] SPECFEM3D_GLOBEDISPLAY


This README assumes you are compiling specfem3d_globe with cuda support for the
della cluster.


SPECFEM3D_GLOBEDISPLAY is a visualization workflow to create map images for the
globe display in Briger Hall

## Prerequisites

- `specfem3d_globe` installed and mesh is generated. Furthermore, the
  environment variable `SPECFEM3D_GLOBE` is set and points to the code's
  directory. How to install specfem and the required depencies is described in the 
  dependencies section below.
- `uv` installed and available in PATH. Instructions to install uv can be found
  [here](https://docs.astral.sh/uv/).

## Usage

The workflow has an input file and 

```bash
TO BE FILLED
```


## Dependencies

For all dependencies, set up the environment as follows:

```bash
module load boost/1.85.0 cudatoolkit/12.8 gcc-toolset/14 openmpi/gcc/4.1.6

export GLOBEDISPLAY_DIR=/scratch/gpfs/TROMP/GLOBEDISPLAY
export GLOBEDISPLAY_DEPENDENCIES_DIR=${GLOBEDISPLAY_DIR}/dependencies
```

### ADIOS2 [Optional for MXX models]

```
ADIOS2_BUILD_DIR=${GLOBEDISPLAY_DEPENDENCIES_DIR}/ADIOS2/build
ADIOS2_SOURCE_DIR=${GLOBEDISPLAY_DEPENDENCIES_DIR}/ADIOS2/source
export ADIOS2_ROOT=${GLOBEDISPLAY_DEPENDENCIES_DIR}/ADIOS2/install

git clone https://github.com/ornladios/ADIOS2.git ${ADIOS2_SOURCE_DIR}

mkdir -p ${ADIOS2_BUILD_DIR}
cd ${ADIOS2_BUILD_DIR}

CC=$(which mpicc) CXX=$(which mpicxx) MPICC=$(which mpicc) 
cmake \
  -DCMAKE_INSTALL_PREFIX=$ADIOS2_ROOT \
  -DADIOS2_USE_MPI=ON \
  -DADIOS2_USE_Fortran=ON \
  -DADIOS2_USE_HDF5=OFF \
  ${ADIOS2_SOURCE_DIR}

make -j 8
make install
```

### SPECEFM3D_GLOBE

```bash
export SPECEM3D_GLOBE=${GLOBEDISPLAY_DIR}/specfem3d_globe
ADIOS2_ROOT=${GLOBEDISPLAY_DEPENDENCIES_DIR}/ADIOS2/install
ADIOS2_CONFIG=${ADIOS2_ROOT}/bin/adios2-config
WITH_ADIOS2="--with-adios2"

git clone https://github.com/geodynamics/specfem3d_globe.git $SPECEM3D_GLOBE
cd $SPECEM3D_GLOBE
make clean
git checkout devel

# Update the constants if necessary, e.g., `constants.h.in`

./configure FC=gfortran CC=gcc MPIFC=mpif90 --with-cuda=cuda11 --with-adios2 ADIOS2_CONFIG=${ADIOS2_ROOT}/bin/adios2-config
```

Now before we continue we need to set up `specfem3d_globe`. First, we need to
generate the mesh for which we need the model files. You can choose from the
model files described in the `Par_file`, or what we are going to do here is use
the resampled GLAD-M25 model (Lei et al, 2019; Sawade et al., 2022).

SOON: or what we are going to do here is use the GLAD-M35 model (Cui et al., 2023).

```bash
cp -r path/to/GLAD-M35 $SPECEM3D_GLOBE/DATA/GLL/model_gll.bp
```

Now we need to make sure to update the `Par_file`.

- Discretization parameters such as `NEX_XI`, `NEX_ETA`
  ```bash
  NCHUNKS                         = 6

  NEX_XI                          = 128
  NEX_ETA                         = 128

  NPROC_XI                        = 2
  NPROC_ETA                       = 2
  ```
- Model
  ```
  MODEL                           = GLL
  ```
- Movie parameter
  ```
  MOVIE_SURFACE                   = .true.
  MOVIE_VOLUME                    = .false.
  MOVIE_COARSE                    = .false.
  NTSTEP_BETWEEN_FRAMES           = 50
  HDUR_MOVIE                      = 25.d0  # Important for smooth wavefield
  ```
- GPU parameters
  ```
  GPU_MODE                        = .true.
  GPU_RUNTIME                     = 1
  GPU_PLATFORM                    = NVIDIA
  GPU_DEVICE                      = *
  ```
- ADIOS2 parameters
  ```
  ADIOS_ENABLED                   = .true.
  ADIOS_FOR_FORWARD_ARRAYS        = .true.
  ADIOS_FOR_MPI_ARRAYS            = .true.
  ADIOS_FOR_ARRAYS_SOLVER         = .true.
  ...
  ```

Note that event is set by the workflow later, and stations are irrelevant since
we are only interested in the wavefield snapshots.


Run the mesh generation

```bash
cd $SPECEM3D_GLOBE
srun -n 24 ./bin/xmeshfem3D
```

Now you are ready to run the simulation with the following command:

```bash
srun -n 24 ./bin/xspecfem3D
```

### Generate pygmt files.

```
./bin/xcreate_movie_GMT_global << EOI
100
-1
1
T
EOI
```

## Install PyGMT

```bash
mamba create --name pygmt --channel conda-forge pygmt
micromamba install -n pygmt gdal geos libgeos -c conda-forge --force-reinstall
mamba activate pygmt
```

Now check whether pygmt is installed correctly by running

```bash
python -c "import pygmt; print(pygmt.__version__)"
```

### Create images for globe display.

