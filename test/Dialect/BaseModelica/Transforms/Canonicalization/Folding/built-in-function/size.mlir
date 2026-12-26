// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// CHECK-LABEL: @staticDimension

func.func @staticDimension(%arg0: tensor<3x?x!bmodelica.real>) -> !bmodelica.int {
    %0 = bmodelica.constant 0 : index
    %1 = bmodelica.size %arg0, %0 : tensor<3x?x!bmodelica.real>, index -> !bmodelica.int
    return %1 : !bmodelica.int

    // CHECK: %[[cst:.*]] = bmodelica.constant #bmodelica<int 3>
    // CHECK: return %[[cst]]
}

// -----

// CHECK-LABEL: @dynamicDimension

func.func @dynamicDimension(%arg0: tensor<3x?x!bmodelica.real>) -> !bmodelica.int {
    %0 = bmodelica.constant 1 : index
    %1 = bmodelica.size %arg0, %0 : tensor<3x?x!bmodelica.real>, index -> !bmodelica.int
    return %1 : !bmodelica.int

    // CHECK: %[[result:.*]] = bmodelica.size
    // CHECK: return %[[result]]
}

// -----

// COM: The out-of-range dimension is left to the runtime checks.

// CHECK-LABEL: @outOfRangeDimension

func.func @outOfRangeDimension(%arg0: tensor<3x?x!bmodelica.real>) -> !bmodelica.int {
    %0 = bmodelica.constant 2 : index
    %1 = bmodelica.size %arg0, %0 : tensor<3x?x!bmodelica.real>, index -> !bmodelica.int
    return %1 : !bmodelica.int

    // CHECK: %[[result:.*]] = bmodelica.size
    // CHECK: return %[[result]]
}
