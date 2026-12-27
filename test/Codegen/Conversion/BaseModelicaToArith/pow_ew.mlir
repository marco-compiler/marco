// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-arith --cse | FileCheck %s

// COM: The element-wise power between scalars is lowered to the power
// COM: operation.

// CHECK-LABEL: @Integer
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.int, %[[arg1:.*]]: !bmodelica.int) -> !bmodelica.int
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.int, !bmodelica.int -> !bmodelica.int
// CHECK: return %[[result]]

func.func @Integer(%arg0 : !bmodelica.int, %arg1 : !bmodelica.int) -> !bmodelica.int {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.int, !bmodelica.int -> !bmodelica.int
    func.return %0 : !bmodelica.int
}

// -----

// CHECK-LABEL: @Real
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.real, %[[arg1:.*]]: !bmodelica.real) -> !bmodelica.real
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.real, !bmodelica.real -> !bmodelica.real
// CHECK: return %[[result]]

func.func @Real(%arg0 : !bmodelica.real, %arg1 : !bmodelica.real) -> !bmodelica.real {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    func.return %0 : !bmodelica.real
}

// -----

// CHECK-LABEL: @IntegerReal
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.int, %[[arg1:.*]]: !bmodelica.real) -> !bmodelica.real
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.int, !bmodelica.real -> !bmodelica.real
// CHECK: return %[[result]]

func.func @IntegerReal(%arg0 : !bmodelica.int, %arg1 : !bmodelica.real) -> !bmodelica.real {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.int, !bmodelica.real -> !bmodelica.real
    func.return %0 : !bmodelica.real
}

// -----

// CHECK-LABEL: @RealInteger
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.real, %[[arg1:.*]]: !bmodelica.int) -> !bmodelica.real
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.real, !bmodelica.int -> !bmodelica.real
// CHECK: return %[[result]]

func.func @RealInteger(%arg0 : !bmodelica.real, %arg1 : !bmodelica.int) -> !bmodelica.real {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.real, !bmodelica.int -> !bmodelica.real
    func.return %0 : !bmodelica.real
}

// -----

// CHECK-LABEL: @IntegerOperandsAndRealResult
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.int, %[[arg1:.*]]: !bmodelica.int) -> !bmodelica.real
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.int, !bmodelica.int -> !bmodelica.real
// CHECK: return %[[result]]

func.func @IntegerOperandsAndRealResult(%arg0 : !bmodelica.int, %arg1 : !bmodelica.int) -> !bmodelica.real {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.int, !bmodelica.int -> !bmodelica.real
    func.return %0 : !bmodelica.real
}

// -----

// CHECK-LABEL: @RealOperandsAndIntegerResult
// CHECK-SAME: (%[[arg0:.*]]: !bmodelica.real, %[[arg1:.*]]: !bmodelica.real) -> !bmodelica.int
// CHECK: %[[result:.*]] = bmodelica.pow %[[arg0]], %[[arg1]] : !bmodelica.real, !bmodelica.real -> !bmodelica.int
// CHECK: return %[[result]]

func.func @RealOperandsAndIntegerResult(%arg0 : !bmodelica.real, %arg1 : !bmodelica.real) -> !bmodelica.int {
    %0 = bmodelica.pow_ew %arg0, %arg1 : !bmodelica.real, !bmodelica.real -> !bmodelica.int
    func.return %0 : !bmodelica.int
}
