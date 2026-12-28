# Build the patched RISC-V GCC

Run `make setup` first. On the supported Ubuntu host, install the native libraries and patch tool for building GCC.

```sh
sudo apt install -y patch libgmp-dev libmpfr-dev libmpc-dev
```

Run the following from the repository root. The build installs a C cross-compiler and uses the assembler and linker from `make fetch-toolchain`.

```sh
(
  set -e
  project="$PWD"
  cache="$project/deps/.work/gcc-cvw"
  archive="$cache/gcc-16.1.0.tar.xz"
  work=$(mktemp -d)
  mkdir -p "$cache" "$work/build"
  if [ ! -f "$archive" ]; then
    curl -fL https://ftp.gnu.org/gnu/gcc/gcc-16.1.0/gcc-16.1.0.tar.xz -o "$archive.part"
    mv "$archive.part" "$archive"
  fi
  printf '%s  %s\n' 50efb4d94c3397aff3b0d61a5abd748b4dd31d9d3f2ab7be05b171d36a510f79 "$archive" | sha256sum -c -
  tar -xf "$archive" -C "$work"
  source_dir="$work/gcc-16.1.0"
  patch -p1 -d "$source_dir" < deps/patches/gcc-16.1-cvw.patch
  patch -p1 -d "$source_dir" < deps/patches/gcc-16.1-xload-pinc.patch

  cd "$work/build"
  "$source_dir/configure" \
    --prefix="$project/deps/tools/riscv-cvw" --target=riscv64-unknown-elf \
    --with-arch=rv64imc --with-abi=lp64 --enable-languages=c \
    --disable-bootstrap --disable-multilib --without-headers \
    --disable-nls --without-isl --without-zstd \
    --with-as="$project/deps/tools/riscv/bin/riscv64-unknown-elf-as" \
    --with-ld="$project/deps/tools/riscv/bin/riscv64-unknown-elf-ld"
  make -j4 all-gcc
  make install-gcc
)
```

Verify the compiler's post-increment load support.

```sh
deps/tools/riscv-cvw/bin/riscv64-unknown-elf-gcc \
  -march=rv64imc -mabi=lp64 -mxload-pinc -dM -E -x c /dev/null |
  grep __riscv_xload_pinc_rtype
```
