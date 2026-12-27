#!/usr/bin/env bash
set -euo pipefail

SOURCE=$(realpath -e -- "$1")
MODEL=$2
RUNTIME_DIR=$(realpath -e -- "$3")
MODELNAME=${MODEL##*.}
OUT_DIR=FMU

shift 3

SOLVER_ARGS=()
if [[ $# -gt 0 ]]; then
    SOLVER_ARGS=("$1")
fi

mkdir -p "$OUT_DIR"
OUT_DIR=$(realpath -e -- "$OUT_DIR")

export LD_LIBRARY_PATH="$RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

WORK_DIR=$(mktemp -d)
trap 'rm -rf -- "$WORK_DIR"' EXIT
cd "$WORK_DIR"

MODELFILE=model_flat.mo
OUTPUT="$MODELNAME.so"
PACK_DIR="$WORK_DIR/package"
BIN_DIR="$PACK_DIR/binaries/x86_64-linux"
DEPS_FILE="$WORK_DIR/$MODELNAME.dependencies.txt"

# Generate Base Modelica
omc --baseModelica -d=nonfScalarize,arrayConnect,vectorizeBindings \
    -i="$MODEL" "$SOURCE" > base_modelica_raw.mo

sed '1,2d;$d' base_modelica_raw.mo > "$MODELFILE"

# Generate the shared library and model description
marco \
    "--model=$MODELNAME" \
    --omc-bypass \
    -O2 \
    -Xmarco=-no-multithreading \
    -Xmarco=-no-equations-runtime-scheduling \
    "$MODELFILE" \
    -fmu \
    "${SOLVER_ARGS[@]}" \
    "-L$RUNTIME_DIR" \
    -Wl,--whole-archive \
    -lMARCORuntimeFMI3_static \
    -lMARCORuntimePrinterDummy \
    -Wl,--no-whole-archive \
    '-Wl,-rpath,$ORIGIN/lib' \
    -no-link-runtime-main \
    -shared \
    -o "$OUTPUT" \
    -Xmarco=-no-read-only-variables-propagation

# Prepare the FMU directory
mkdir -p "$BIN_DIR/lib"

cp "$MODELNAME/modelDescription.xml" "$PACK_DIR/"
cp "$OUTPUT" "$BIN_DIR/"

# Collect shared library dependencies
ldd "$OUTPUT" > "$DEPS_FILE"

if grep -q 'not found' "$DEPS_FILE"; then
    cat "$DEPS_FILE" >&2
    exit 1
fi

while read -r soname library_path; do
    case "$soname" in
        libMARCORuntime*.so*|libsundials_*.so*|\
        libklu.so*|libamd.so*|libcolamd.so*|\
        libbtf.so*|libsuitesparseconfig.so*|libopenblas*.so*|\
        libblas.so*|liblapack.so*|libgfortran.so*|libquadmath.so*|libgomp.so*)
            cp -L "$library_path" "$BIN_DIR/lib/$soname"
            ;;
    esac
done < <(awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' "$DEPS_FILE")

# Set relative library search paths
for library in "$BIN_DIR/lib/"*.so*; do
    [[ -f "$library" ]] || continue
    patchelf --set-rpath '$ORIGIN' "$library"
done

patchelf --set-rpath '$ORIGIN/lib' "$BIN_DIR/$OUTPUT"

# Create the FMU archive
cd "$PACK_DIR"
zip -q -r "$WORK_DIR/$MODELNAME.fmu" modelDescription.xml binaries

mv "$WORK_DIR/$MODELNAME.fmu" "$OUT_DIR/"