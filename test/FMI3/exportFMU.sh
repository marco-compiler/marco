#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/opt/patchelf/usr/bin:$PATH"
MARCO=${MARCO:-"$HOME/MARCO/marco/marco/build/bin/marco"}
OMC=${OMC:-omc}
RUNTIME_DIR=${RUNTIME_DIR:-/opt/marco_rt/lib}
SUNDIALS_LIB_DIR=${SUNDIALS_LIB_DIR:-/opt/sundials/lib}
OUT_DIR=${OUT_DIR:-FMU}

SOURCE=$(realpath -e -- "$1")
MODEL=$2
shift 2
MODELNAME=${MODEL##*.}
SOLVER_ARGS=()
if (( $# )) && [[ $1 != --* ]]; then
    MODELNAME=${1:-$MODELNAME}
    shift
fi
case ${1:-} in
    --solver) SOLVER_ARGS=("--solver=${2:?Missing solver name}"); shift 2 ;;
    --solver=) exit 2 ;;
    --solver=*) SOLVER_ARGS=("$1"); shift ;;
esac
[[ $# == 0 ]] || exit 2
[[ "$MODELNAME" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || exit 2

mkdir -p -- "$OUT_DIR"
OUT_DIR=$(realpath -- "$OUT_DIR")
RUNTIME_DIR=$(realpath -e -- "$RUNTIME_DIR")
MARCO=$(command -v "$MARCO")
OMC=$(command -v "$OMC")
MARCO=$(realpath -e -- "$MARCO")
OMC=$(realpath -e -- "$OMC")

export LD_LIBRARY_PATH="$RUNTIME_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -d "$SUNDIALS_LIB_DIR" ]]; then
    export LD_LIBRARY_PATH="$(realpath -- "$SUNDIALS_LIB_DIR"):$LD_LIBRARY_PATH"
fi

WORK_DIR=$(mktemp -d)
trap 'rm -rf -- "$WORK_DIR"' EXIT
cd "$WORK_DIR"

OUTPUT="$MODELNAME.so"
BIN_DIR="package/binaries/x86_64-linux"
DEPS_FILE="$MODELNAME.dependencies.txt"

"$OMC" --baseModelica -d=nonfScalarize,arrayConnect,vectorizeBindings \
    -i="$MODEL" "$SOURCE" | sed '1,2d;$d' > model_flat.mo

"$MARCO" "--model=$MODELNAME" --omc-bypass -O2 \
    -Xmarco=-no-multithreading \
    -Xmarco=-no-equations-runtime-scheduling \
    model_flat.mo -fmu "${SOLVER_ARGS[@]}" "-L$RUNTIME_DIR" \
    -Wl,--whole-archive -lMARCORuntimeFMI3_static -lMARCORuntimePrinterDummy \
    -Wl,--no-whole-archive '-Wl,-rpath,$ORIGIN/lib' \
    -no-link-runtime-main -shared -o "$OUTPUT" \
    -Xmarco=-no-read-only-variables-propagation

mkdir -p "$BIN_DIR/lib"
cp "$MODELNAME/modelDescription.xml" package/
cp "$OUTPUT" "$BIN_DIR/"
ldd "$OUTPUT" > "$DEPS_FILE"
if grep 'not found' "$DEPS_FILE" >&2; then
    exit 1
fi

awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' "$DEPS_FILE" |
while read -r soname library_path; do
    case "$soname" in
        libMARCORuntime*.so*|libsundials_*.so*|\
        libklu.so*|libamd.so*|libcolamd.so*|\
        libbtf.so*|libsuitesparseconfig.so*|libopenblas*.so*|\
        libblas.so*|liblapack.so*|libgfortran.so*|libquadmath.so*|libgomp.so*)
            cp -L -- "$library_path" "$BIN_DIR/lib/$soname"
            patchelf --set-rpath '$ORIGIN' "$BIN_DIR/lib/$soname"
            ;;
    esac
done
patchelf --set-rpath '$ORIGIN/lib' "$BIN_DIR/$OUTPUT"

(
    cd package
    zip -qr "../$MODELNAME.fmu" modelDescription.xml binaries
)
mv -f -- "$MODELNAME.fmu" "$DEPS_FILE" "$OUT_DIR/"
