// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @getTotalNumOfFloatVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 3 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalSizeOfFloatVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 7 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalNumOfIntegerVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 1 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalSizeOfIntegerVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 1 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalNumOfBooleanVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 1 : i64
// CHECK-NEXT:  return %[[result]] : i64
// CHECK-NEXT:  }

// CHECK:       func.func @getTotalSizeOfBooleanVariable() -> i64 {
// CHECK-NEXT:  %[[result:.*]] = arith.constant 3 : i64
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

func.func @fmi3_getter_3(%arg0: memref<i64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_getter_4(%arg0: memref<3xi1>) -> i1 {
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

func.func @fmi3_setter_3(%arg0: memref<i64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_4(%arg0: memref<3xi1>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_5(%arg0: memref<2xf64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

fmi3.float_vars [1 : i32, 2 : i32, 5 : i32] {dim = [[2, 2], [], [2]]} : f64
fmi3.int_vars [3 : i32] {dim = [[]]} : i64
fmi3.bool_vars [4 : i32] {dim = [[3]]} : i1
