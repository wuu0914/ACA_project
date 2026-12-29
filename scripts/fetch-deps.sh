#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DOWNLOAD_DIR="$PROJECT_ROOT/deps/.work/downloads"
CHECK_ONLY=false

usage() {
    cat <<'EOF'
Usage: scripts/fetch-deps.sh [--check] {all|toolchain|spike|model|build-cvw-gcc|tflite-reference|cvw}

Without --check, fetch and install the dependency pinned by its TOML manifest.
With --check, validate the local dependency without accessing the network.
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

# Read the string values used by this project's small, checked-in TOML
# manifests. Keeping bootstrap code dependency-free lets this run before the
# uv environments have been created.
toml_string() {
    local file=$1 section=$2 key=$3 value
    value=$(
        awk -v wanted_section="[$section]" -v wanted_key="$key" '
            /^[[:space:]]*\[/ {
                active = ($0 == wanted_section)
                next
            }
            active {
                line = $0
                sub(/^[[:space:]]*/, "", line)
                if (index(line, wanted_key) != 1) next
                rest = substr(line, length(wanted_key) + 1)
                if (rest !~ /^[[:space:]]*=/) next
                sub(/^[[:space:]]*=[[:space:]]*/, "", rest)
                if (rest !~ /^"[^"]*"[[:space:]]*$/) next
                sub(/^"/, "", rest)
                sub(/"[[:space:]]*$/, "", rest)
                print rest
                exit
            }
        ' "$file"
    )
    [[ -n "$value" ]] || die "missing [$section].$key in ${file#$PROJECT_ROOT/}"
    printf '%s\n' "$value"
}

resolve_project_path() {
    local relative=$1
    [[ "$relative" != /* ]] || die "manifest path must be relative: $relative"
    [[ "/$relative/" != *"/../"* ]] || die "manifest path may not contain '..': $relative"
    printf '%s/%s\n' "$PROJECT_ROOT" "$relative"
}

verify_sha256() {
    local file=$1 expected=$2 actual
    [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || die "invalid SHA256 in manifest: $expected"
    [[ -f "$file" ]] || return 1
    actual=$(sha256sum "$file" | awk '{print $1}')
    [[ "$actual" == "$expected" ]]
}

download() {
    local url=$1 expected=$2 output=$3 temporary
    mkdir -p "$(dirname -- "$output")" || return 1

    if verify_sha256 "$output" "$expected"; then
        printf 'Using cached %s\n' "${output#$PROJECT_ROOT/}"
        return
    fi

    temporary="${output}.part"
    rm -f -- "$temporary"
    printf 'Downloading %s\n' "$url"
    if command -v curl >/dev/null 2>&1; then
        curl --fail --location --retry 3 --output "$temporary" "$url" || { rm -f -- "$temporary"; return 1; }
    elif command -v wget >/dev/null 2>&1; then
        wget --output-document="$temporary" "$url" || { rm -f -- "$temporary"; return 1; }
    else
        die "curl or wget is required"
    fi

    verify_sha256 "$temporary" "$expected" || {
        rm -f -- "$temporary"
        die "SHA256 mismatch for $(basename -- "$output")"
    }
    mv -f -- "$temporary" "$output"
}

toolchain_version() {
    local gcc="$1/bin/riscv64-unknown-elf-gcc"
    [[ -x "$gcc" ]] || return 1
    if [[ -n "${CVW_HOST_BIN:-}" && -x "$CVW_HOST_BIN/riscv64-unknown-elf-gcc" ]]; then
        gcc="$CVW_HOST_BIN/riscv64-unknown-elf-gcc"
    fi
    "$gcc" --version | sed -n '1p'
}

check_toolchain() {
    local manifest="$PROJECT_ROOT/deps/manifests/riscv-toolchain.toml"
    local prefix gcc_version gcc
    prefix=$(resolve_project_path "$(toml_string "$manifest" toolchain install_prefix)")
    gcc_version=$(toml_string "$manifest" toolchain gcc_version)
    gcc="$prefix/bin/riscv64-unknown-elf-gcc"
    [[ -x "$gcc" ]] || die "toolchain is missing; run 'make fetch-toolchain'"
    toolchain_version "$prefix" | grep -Fq "$gcc_version" ||
        die "installed toolchain does not report GCC $gcc_version"
    printf 'OK toolchain: GCC %s\n' "$gcc_version"
}

fetch_toolchain() {
    local manifest="$PROJECT_ROOT/deps/manifests/riscv-toolchain.toml"
    local archive url expected prefix cached staging payload
    archive=$(toml_string "$manifest" toolchain archive)
    url=$(toml_string "$manifest" toolchain url)
    expected=$(toml_string "$manifest" toolchain sha256)
    prefix=$(resolve_project_path "$(toml_string "$manifest" toolchain install_prefix)")
    cached="$DOWNLOAD_DIR/$archive"

    if toolchain_version "$prefix" | grep -Fq "$(toml_string "$manifest" toolchain gcc_version)"; then
        printf 'OK toolchain: GCC %s\n' "$(toml_string "$manifest" toolchain gcc_version)"
        return
    fi

    download "$url" "$expected" "$cached"
    [[ ! -e "$prefix" ]] || die "$prefix already exists but does not match the manifest; move it aside and retry"

    mkdir -p "$PROJECT_ROOT/deps/.work" "$(dirname -- "$prefix")"
    staging=$(mktemp -d "$PROJECT_ROOT/deps/.work/toolchain.XXXXXX")
    trap 'rm -rf -- "$staging"' RETURN
    tar --no-same-owner -xJf "$cached" -C "$staging"

    payload="$staging"
    if [[ -d "$staging/riscv" ]]; then
        payload="$staging/riscv"
    fi
    mv -- "$payload" "$prefix"
    trap - RETURN
    [[ "$payload" == "$staging" ]] || rm -rf -- "$staging"
    check_toolchain
}

build_cvw_gcc() (
    local manifest="$PROJECT_ROOT/deps/manifests/riscv-toolchain.toml"
    local prefix="$PROJECT_ROOT/deps/tools/riscv-cvw"
    local stock="$PROJECT_ROOT/deps/tools/riscv/bin/riscv64-unknown-elf"
    local compiler="$prefix/bin/riscv64-unknown-elf-gcc"
    local stamp="$prefix/.project-build"
    local version url expected signature archive work source
    version=$(toml_string "$manifest" patched_gcc version)
    url=$(toml_string "$manifest" patched_gcc url)
    expected=$(toml_string "$manifest" patched_gcc sha256)
    local -a patches=("$PROJECT_ROOT"/deps/patches/gcc-16.1-{cvw,xload-pinc}.patch)
    signature=$(printf '%s\n' "$expected" "$(sha256sum < "${patches[0]}")" "$(sha256sum < "${patches[1]}")")
    if [[ -x "$compiler" && -f "$stamp" && $(cat "$stamp") == "$signature" ]]; then
        printf 'OK patched GCC: %s\n' "$version"
        return
    fi

    [[ -x "$stock-as" && -x "$stock-ld" ]] || die "run make fetch-toolchain first"
    command -v patch >/dev/null || die "install patch"
    archive="$DOWNLOAD_DIR/gcc-$version.tar.xz"
    download "$url" "$expected" "$archive"
    work=$(mktemp -d "$PROJECT_ROOT/deps/.work/gcc-cvw.XXXXXX")
    trap 'if [[ -f "$stamp" && $(cat "$stamp") == "$signature" ]]; then rm -rf -- "$work"; else printf "GCC build files: %s\n" "$work" >&2; fi' EXIT
    tar --no-same-owner -xf "$archive" -C "$work"
    source="$work/gcc-$version"
    patch -p1 -d "$source" < "${patches[0]}"
    patch -p1 -d "$source" < "${patches[1]}"
    mkdir "$work/build"
    cd "$work/build"
    "$source/configure" \
        --prefix="$prefix" --target=riscv64-unknown-elf \
        --with-arch=rv64imc --with-abi=lp64 --enable-languages=c \
        --disable-bootstrap --disable-multilib --without-headers \
        --disable-nls --without-isl --without-zstd \
        --with-as="$stock-as" --with-ld="$stock-ld"
    make -j"${JOBS:-8}" all-gcc
    make install-gcc
    "$compiler" -march=rv64imc -mabi=lp64 -mxload-pinc -dM -E -x c /dev/null |
        grep '^#define __riscv_xload_pinc_rtype 1$'
    printf '%s\n' "$signature" > "$stamp"
    printf 'OK patched GCC: %s\n' "$version"
)

check_spike() {
    local manifest="$PROJECT_ROOT/deps/manifests/spike.toml"
    local source expected actual
    source=$(resolve_project_path "$(toml_string "$manifest" spike source)")
    expected=$(toml_string "$manifest" spike commit)
    [[ -d "$source/.git" ]] || die "Spike source is missing; run 'make fetch-spike'"
    actual=$(git -C "$source" rev-parse HEAD)
    [[ "$actual" == "$expected" ]] || die "Spike is at $actual, expected $expected"
    [[ -z "$(git -C "$source" status --short)" ]] || die "Spike source has uncommitted changes"
    printf 'OK spike: %s\n' "$expected"
}

fetch_spike() {
    local manifest="$PROJECT_ROOT/deps/manifests/spike.toml"
    local repository commit source origin
    repository=$(toml_string "$manifest" spike repository)
    commit=$(toml_string "$manifest" spike commit)
    source=$(resolve_project_path "$(toml_string "$manifest" spike source)")

    if [[ -d "$source/.git" ]]; then
        origin=$(git -C "$source" remote get-url origin)
        [[ "$origin" == "$repository" ]] || die "Spike origin is $origin, expected $repository"
        if [[ "$(git -C "$source" rev-parse HEAD)" == "$commit" ]]; then
            check_spike
            return
        fi
        [[ -z "$(git -C "$source" status --short)" ]] || die "refusing to replace modified Spike source"
    else
        [[ ! -e "$source" ]] || rmdir "$source" 2>/dev/null || die "$source exists and is not an empty Git checkout"
        mkdir -p "$source"
        git -C "$source" init --quiet
        git -C "$source" remote add origin "$repository"
    fi

    git -C "$source" fetch --depth 1 origin "$commit"
    git -C "$source" checkout --quiet --detach FETCH_HEAD
    check_spike
}

check_cvw() {
    local manifest="$PROJECT_ROOT/deps/manifests/cvw.toml"
    local source expected actual
    source=$(resolve_project_path "$(toml_string "$manifest" cvw source)")
    expected=$(toml_string "$manifest" cvw commit)
    [[ -d "$source/.git" ]] || die "CV-Wally source is missing; run 'make fetch-cvw'"
    actual=$(git -C "$source" rev-parse HEAD)
    [[ "$actual" == "$expected" ]] || die "CV-Wally is at $actual, expected $expected"
    # Final RTL configurations check out the pinned commit in separate build trees.
    # The source checkout can also hold local synthesis settings.
    printf 'OK CV-Wally: %s\n' "$expected"
}

fetch_cvw() {
    local manifest="$PROJECT_ROOT/deps/manifests/cvw.toml"
    local repository commit source origin
    repository=$(toml_string "$manifest" cvw repository)
    commit=$(toml_string "$manifest" cvw commit)
    source=$(resolve_project_path "$(toml_string "$manifest" cvw source)")

    if [[ -d "$source/.git" ]]; then
        origin=$(git -C "$source" remote get-url origin)
        [[ "$origin" == "$repository" ]] || die "CV-Wally origin is $origin, expected $repository"
        if [[ "$(git -C "$source" rev-parse HEAD)" == "$commit" ]]; then
            check_cvw
            return
        fi
        [[ -z "$(git -C "$source" status --short)" ]] || die "refusing to replace modified CV-Wally source"
    else
        [[ ! -e "$source" ]] || rmdir "$source" 2>/dev/null || die "$source exists and is not an empty Git checkout"
        mkdir -p "$source"
        git -C "$source" init --quiet
        git -C "$source" remote add origin "$repository"
    fi

    git -C "$source" fetch --depth 1 origin "$commit"
    git -C "$source" checkout --quiet --detach FETCH_HEAD
    check_cvw
}

check_git_source() {
    local section=$1 label=$2
    local manifest="$PROJECT_ROOT/deps/manifests/tflite-reference.toml"
    local source expected actual
    source=$(resolve_project_path "$(toml_string "$manifest" "$section" source)")
    expected=$(toml_string "$manifest" "$section" commit)
    [[ -d "$source/.git" ]] || die "$label source is missing; run 'make fetch-tflite-reference'"
    actual=$(git -C "$source" rev-parse HEAD)
    [[ "$actual" == "$expected" ]] || die "$label is at $actual, expected $expected"
    [[ -z "$(git -C "$source" status --short)" ]] || die "$label source has uncommitted changes"
    printf 'OK %s: %s\n' "$label" "$expected"
}

fetch_git_source() {
    local section=$1 label=$2 sparse_path=${3:-}
    local manifest="$PROJECT_ROOT/deps/manifests/tflite-reference.toml"
    local repository commit source origin
    repository=$(toml_string "$manifest" "$section" repository)
    commit=$(toml_string "$manifest" "$section" commit)
    source=$(resolve_project_path "$(toml_string "$manifest" "$section" source)")

    if [[ -d "$source/.git" ]]; then
        origin=$(git -C "$source" remote get-url origin)
        [[ "$origin" == "$repository" ]] || die "$label origin is $origin, expected $repository"
        if [[ "$(git -C "$source" rev-parse HEAD)" == "$commit" ]]; then
            check_git_source "$section" "$label"
            return
        fi
        [[ -z "$(git -C "$source" status --short)" ]] || die "refusing to replace modified $label source"
    else
        [[ ! -e "$source" ]] || rmdir "$source" 2>/dev/null || die "$source exists and is not an empty Git checkout"
        mkdir -p "$source"
        git -C "$source" init --quiet
        git -C "$source" remote add origin "$repository"
    fi

    if [[ -n "$sparse_path" ]]; then
        git -C "$source" sparse-checkout init --cone
        git -C "$source" sparse-checkout set "$sparse_path"
        git -C "$source" fetch --depth 1 --filter=blob:none origin "$commit"
    else
        git -C "$source" fetch --depth 1 origin "$commit"
    fi
    git -C "$source" checkout --quiet --detach FETCH_HEAD
    check_git_source "$section" "$label"
}

check_tflite_reference() {
    check_git_source tensorflow TensorFlow
    check_git_source gemmlowp gemmlowp
    check_git_source ruy Ruy
}

fetch_tflite_reference() {
    local manifest="$PROJECT_ROOT/deps/manifests/tflite-reference.toml"
    local sparse_path
    sparse_path=$(toml_string "$manifest" tensorflow sparse_path)
    fetch_git_source tensorflow TensorFlow "$sparse_path"
    fetch_git_source gemmlowp gemmlowp
    fetch_git_source ruy Ruy
}

verify_tflite_model() {
    local manifest=$1 section=$2 path=$3
    verify_sha256 "$path" "$(toml_string "$manifest" "$section" sha256)" ||
        verify_sha256 "$path" "$(toml_string "$manifest" "$section" mirror_sha256)"
}

check_model() {
    local manifest="$PROJECT_ROOT/models/manifest.toml"
    local section path expected
    for section in efficientnet_lite0_int8 efficientnet_lite0_fp32; do
        path=$(resolve_project_path "$(toml_string "$manifest" "$section" path)")
        verify_tflite_model "$manifest" "$section" "$path" ||
            die "$section is missing or has the wrong SHA256; run 'make fetch-model'"
        printf 'OK model: %s\n' "${path#$PROJECT_ROOT/}"
    done

    path=$(resolve_project_path "$(toml_string "$manifest" efficientnet_lite0_pytorch path)")
    expected=$(toml_string "$manifest" efficientnet_lite0_pytorch weights_sha256)
    verify_sha256 "$path" "$expected" || die "PyTorch weights are missing or have the wrong SHA256; run 'make fetch-model'"
    printf 'OK model: %s\n' "${path#$PROJECT_ROOT/}"

    for section in phase1_1_test_image imagenet_labels; do
        path=$(resolve_project_path "$(toml_string "$manifest" "$section" path)")
        expected=$(toml_string "$manifest" "$section" sha256)
        verify_sha256 "$path" "$expected" || die "$section is missing or has the wrong SHA256"
        printf 'OK test data: %s\n' "${path#$PROJECT_ROOT/}"
    done
}

fetch_model() {
    local manifest="$PROJECT_ROOT/models/manifest.toml"
    local url archive_sha path model_sha archive staging candidate section
    local need_archive=false
    url=$(toml_string "$manifest" efficientnet_lite0_int8 source_archive_url)
    archive_sha=$(toml_string "$manifest" efficientnet_lite0_int8 source_archive_sha256)
    archive="$DOWNLOAD_DIR/efficientnet-lite0.tar.gz"

    for section in efficientnet_lite0_int8 efficientnet_lite0_fp32; do
        path=$(resolve_project_path "$(toml_string "$manifest" "$section" path)")
        verify_tflite_model "$manifest" "$section" "$path" || need_archive=true
    done

    if [[ -n ${MODEL_ARCHIVE:-} ]]; then
        archive=$MODEL_ARCHIVE
        verify_sha256 "$archive" "$archive_sha" || die "MODEL_ARCHIVE is missing or has the wrong SHA256"
        need_archive=true
    fi

    if $need_archive && { [[ -n ${MODEL_ARCHIVE:-} ]] || download "$url" "$archive_sha" "$archive"; }; then
        mkdir -p "$PROJECT_ROOT/deps/.work"
        staging=$(mktemp -d "$PROJECT_ROOT/deps/.work/model.XXXXXX")
        trap 'rm -rf -- "$staging"' RETURN
        tar --no-same-owner -xzf "$archive" -C "$staging"
        for section in efficientnet_lite0_int8 efficientnet_lite0_fp32; do
            path=$(resolve_project_path "$(toml_string "$manifest" "$section" path)")
            model_sha=$(toml_string "$manifest" "$section" sha256)
            candidate=$(find "$staging" -type f -name "$(basename -- "$path")" -print -quit)
            [[ -n "$candidate" ]] || die "$(basename -- "$path") was not found in the verified archive"
            verify_sha256 "$candidate" "$model_sha" || die "extracted $(basename -- "$path") has the wrong SHA256"
            mkdir -p "$(dirname -- "$path")"
            mv -f -- "$candidate" "$path"
        done
        rm -rf -- "$staging"
        trap - RETURN
    elif $need_archive; then
        printf 'Official TFLite archive is unavailable. Trying the pinned TFLite mirror.\n' >&2
        for section in efficientnet_lite0_int8 efficientnet_lite0_fp32; do
            path=$(resolve_project_path "$(toml_string "$manifest" "$section" path)")
            if verify_tflite_model "$manifest" "$section" "$path"; then continue; fi
            url=$(toml_string "$manifest" "$section" mirror_url)
            model_sha=$(toml_string "$manifest" "$section" mirror_sha256)
            download "$url" "$model_sha" "$path" ||
                die "TFLite mirror unavailable; run make fetch-model MODEL_ARCHIVE=/path/to/efficientnet-lite0.tar.gz"
        done
    fi

    path=$(resolve_project_path "$(toml_string "$manifest" efficientnet_lite0_pytorch path)")
    model_sha=$(toml_string "$manifest" efficientnet_lite0_pytorch weights_sha256)
    url=$(toml_string "$manifest" efficientnet_lite0_pytorch weights_url)
    if ! verify_sha256 "$path" "$model_sha"; then
        download "$url" "$model_sha" "$DOWNLOAD_DIR/$(basename -- "$path")"
        mkdir -p "$(dirname -- "$path")"
        cp -- "$DOWNLOAD_DIR/$(basename -- "$path")" "$path"
    fi
    check_model
}

if [[ ${1:-} == "--check" ]]; then
    CHECK_ONLY=true
    shift
fi

target=${1:-}
[[ $# -eq 1 ]] || { usage >&2; exit 2; }

case "$target" in
    toolchain)
        if $CHECK_ONLY; then check_toolchain; else fetch_toolchain; fi
        ;;
    build-cvw-gcc)
        $CHECK_ONLY && die "use make build-cvw-gcc to install or verify the patched compiler"
        build_cvw_gcc
        ;;
    spike)
        if $CHECK_ONLY; then check_spike; else fetch_spike; fi
        ;;
    model)
        if $CHECK_ONLY; then check_model; else fetch_model; fi
        ;;
    tflite-reference)
        if $CHECK_ONLY; then check_tflite_reference; else fetch_tflite_reference; fi
        ;;
    cvw)
        if $CHECK_ONLY; then check_cvw; else fetch_cvw; fi
        ;;
    all)
        if $CHECK_ONLY; then
            check_toolchain
            check_spike
            check_model
            check_tflite_reference
            check_cvw
        else
            fetch_toolchain
            fetch_spike
            fetch_model
            fetch_tflite_reference
            fetch_cvw
        fi
        ;;
    *) usage >&2; exit 2 ;;
esac
