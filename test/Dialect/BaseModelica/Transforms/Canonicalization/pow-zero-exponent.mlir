// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @Integer

func.func @Integer(%0: !bmodelica.int) -> (!bmodelica.int) {
    %cst = bmodelica.constant #bmodelica<int 0>
    %result = bmodelica.pow %0, %cst : !bmodelica.int, !bmodelica.int -> !bmodelica.int
    return %result : !bmodelica.int

    // CHECK: %[[result:.*]] = bmodelica.constant #bmodelica<int 1>
    // CHECK: return %[[result]]
}

// -----

// CHECK-LABEL: @Real

func.func @Real(%0: !bmodelica.real) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<real 0.0>
    %result = bmodelica.pow %0, %cst : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: %[[result:.*]] = bmodelica.constant #bmodelica<real 1.000000e+00>
    // CHECK: return %[[result]]
}

// -----

// CHECK-LABEL: @IntegerReal

func.func @IntegerReal(%0: !bmodelica.int) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<real 0.0>
    %result = bmodelica.pow %0, %cst : !bmodelica.int, !bmodelica.real -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: %[[result:.*]] = bmodelica.constant #bmodelica<real 1.000000e+00>
    // CHECK: return %[[result]]
}

// -----

// CHECK-LABEL: @RealInteger

func.func @RealInteger(%0: !bmodelica.real) -> (!bmodelica.real) {
    %cst = bmodelica.constant #bmodelica<int 0>
    %result = bmodelica.pow %0, %cst : !bmodelica.real, !bmodelica.int -> !bmodelica.real
    return %result : !bmodelica.real

    // CHECK: %[[result:.*]] = bmodelica.constant #bmodelica<real 1.000000e+00>
    // CHECK: return %[[result]]
}

// -----

// COM: The power of a matrix with a zero exponent is the identity matrix.

// CHECK-LABEL: @Matrix

func.func @Matrix(%0: tensor<2x2x!bmodelica.real>) -> (tensor<2x2x!bmodelica.real>) {
    %cst = bmodelica.constant #bmodelica<int 0>
    %result = bmodelica.pow %0, %cst : tensor<2x2x!bmodelica.real>, !bmodelica.int -> tensor<2x2x!bmodelica.real>
    return %result : tensor<2x2x!bmodelica.real>

    // CHECK-NOT: bmodelica.pow
    // CHECK: %[[result:.*]] = bmodelica.identity %{{.*}} : index -> tensor<2x2x!bmodelica.real>
    // CHECK: return %[[result]]
}

// -----

// COM: The power of a matrix with dynamic sizes and a zero exponent is the
// COM: identity matrix.

// CHECK-LABEL: @DynamicMatrix
// CHECK-SAME: (%[[arg0:.*]]: tensor<?x?x!bmodelica.real>)

func.func @DynamicMatrix(%0: tensor<?x?x!bmodelica.real>) -> (tensor<?x?x!bmodelica.real>) {
    %cst = bmodelica.constant #bmodelica<int 0>
    %result = bmodelica.pow %0, %cst : tensor<?x?x!bmodelica.real>, !bmodelica.int -> tensor<?x?x!bmodelica.real>
    return %result : tensor<?x?x!bmodelica.real>

    // CHECK-NOT: bmodelica.pow
    // CHECK: %[[size:.*]] = bmodelica.size %[[arg0]]
    // CHECK: %[[result:.*]] = bmodelica.identity %[[size]] : index -> tensor<?x?x!bmodelica.real>
    // CHECK: return %[[result]]
}

// -----

// COM: The power of a matrix with a zero exponent is the identity matrix.

// CHECK-LABEL: @constantMatrix

func.func @constantMatrix() -> (tensor<2x2x!bmodelica.real>) {
    %base = bmodelica.constant #bmodelica.dense_real<[1.0, 2.0, 3.0, 4.0]> : tensor<2x2x!bmodelica.real>
    %cst = bmodelica.constant #bmodelica<int 0>
    %result = bmodelica.pow %base, %cst : tensor<2x2x!bmodelica.real>, !bmodelica.int -> tensor<2x2x!bmodelica.real>
    return %result : tensor<2x2x!bmodelica.real>

    // CHECK-NOT: bmodelica.pow
    // CHECK: %[[result:.*]] = bmodelica.identity
    // CHECK: return %[[result]]
}
