// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @Integer
// CHECK-SAME: (%[[arg:.*]]: !bmodelica.int)

func.func @Integer(%0: !bmodelica.int) -> (!bmodelica.int) {
    %cst = bmodelica.constant #bmodelica<int 1>
    %result = bmodelica.pow %0, %cst : !bmodelica.int, !bmodelica.int -> !bmodelica.int
    return %result : !bmodelica.int

    // CHECK: return %[[arg]]
}

// -----

// CHECK-LABEL: @Real
// CHECK-SAME: (%[[arg:.*]]: !bmodelica.real)

func.func @Real(%0: !bmodelica.real) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<real 1.0>
    %result = bmodelica.pow %0, %cst : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: return %[[arg]]
}

// -----

// CHECK-LABEL: @IntegerReal
// CHECK-SAME: (%[[arg:.*]]: !bmodelica.int)

func.func @IntegerReal(%0: !bmodelica.int) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<real 1.0>
    %result = bmodelica.pow %0, %cst : !bmodelica.int, !bmodelica.real -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: %[[result:.*]] = bmodelica.cast %[[arg]] : !bmodelica.int -> !bmodelica.real
    // CHECK: return %[[result]]
}

// -----

// CHECK-LABEL: @RealInteger
// CHECK-SAME: (%[[arg:.*]]: !bmodelica.real)

func.func @RealInteger(%0: !bmodelica.real) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<int 1>
    %result = bmodelica.pow %0, %cst : !bmodelica.real, !bmodelica.int -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: return %[[arg]]
}

// -----

// COM: The power of a matrix with a unitary exponent is the matrix itself.

// CHECK-LABEL: @Matrix
// CHECK-SAME: (%[[arg0:.*]]: tensor<2x2x!bmodelica.real>)

func.func @Matrix(%0: tensor<2x2x!bmodelica.real>) -> (tensor<2x2x!bmodelica.real>) {
    %cst = bmodelica.constant #bmodelica<int 1>
    %result = bmodelica.pow %0, %cst : tensor<2x2x!bmodelica.real>, !bmodelica.int -> tensor<2x2x!bmodelica.real>
    return %result : tensor<2x2x!bmodelica.real>

    // CHECK-NOT: bmodelica.pow
    // CHECK: return %[[arg0]]
}
