# Makefile for compiling Fortran reader with f2py

# Fortran compiler (use gfortran by default)
FC = gfortran

# Module name
MODULE = fortran_reader

# Source file
SRC = reader.f90

# Default target
all: $(MODULE)

# Compile the Fortran module
$(MODULE): $(SRC)
	f2py -c $(SRC) -m $(MODULE) --fcompiler=$(FC)
	@echo "Successfully compiled $(MODULE)"
	@echo "Module can be imported in Python with: from fortran_reader import ..."

# Clean up compiled files
clean:
	rm -f *.so *.o *.mod *.pyf fortran_reader*.so

# Install (copy to parent directory for easy import)
install: $(MODULE)
	cp fortran_reader*.so ../

.PHONY: all clean install
