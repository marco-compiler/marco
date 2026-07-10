// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @getTotalNumOfFloatVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 3 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalSizeOfFloatVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 7 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

func.func @fmi3_getter_1(%arg0: memref<2x2xf64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_getter_2(%arg0: memref<f64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_getter_5(%arg0: memref<2xf64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}
func.func @fmi3_setter_1(%arg0: memref<2x2xf64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_2(%arg0: memref<f64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_5(%arg0: memref<2xf64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

fmi3.float_vars [1 : i32, 2 : i32, 5 : i32] {dim = [[2, 2], [], [2]]}
