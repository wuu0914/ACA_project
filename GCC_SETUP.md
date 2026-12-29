# Patched RISC-V GCC

`make setup` builds and installs the patched GCC in `deps/tools/riscv-cvw/`.
The host packages for this build are listed in the README. B0 uses the stock
toolchain. B1–B4 use the patched compiler for the optimized kernels.

To build this dependency on its own, run the following from the repository
root. `JOBS` controls the build parallelism.

```sh
make build-cvw-gcc JOBS=8
```

The build verifies the GCC source archive against the manifest, applies the
CV-Wally scheduling patch and the post-increment load patch, and checks the
installed compiler for the R-type load builtin. Later runs reuse the compiler
when its source and patch fingerprints match.
