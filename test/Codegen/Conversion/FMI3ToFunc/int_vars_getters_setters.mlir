// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @getIntegerVariableValue(%[[vr:.*]]: i64, %[[value:.*]]: memref<?xi64>) -> i1 {
// CHECK-NEXT:      %[[default:.*]] = arith.constant false
// CHECK-NEXT:      cf.switch %[[vr]] : i64, [
// CHECK-DAG:           default: ^[[out:.*]](%[[default]] : i1),
// CHECK-DAG:           1: ^[[var0:.*]],
// CHECK-DAG:           2: ^[[var1:.*]],
// CHECK-DAG:           5: ^[[var2:.*]]
// CHECK-NEXT:  ]
// CHECK-NEXT:  ^[[var0]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<4xi64>
// CHECK-NEXT:      %[[expand:.*]] = memref.expand_shape %[[cast]] {{\[\[0, 1\]\]}} output_shape [2, 2] : memref<4xi64> into memref<2x2xi64>
// CHECK-NEXT:      %[[var_result:.*]] = call @fmi3_getter_1(%[[expand]]) : (memref<2x2xi64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[var1]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<1xi64>
// CHECK-NEXT:      %[[collapse:.*]] = memref.collapse_shape %[[cast]] [] : memref<1xi64> into memref<i64>
// CHECK-NEXT:      %[[var_result:.*]] = call @fmi3_getter_2(%[[collapse]]) : (memref<i64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[var2]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<2xi64>
// CHECK-NEXT:      %[[var_result:.*]] = call @fmi3_getter_5(%[[cast]]) : (memref<2xi64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[out]](%[[result:.*]]: i1):
// CHECK-NEXT:      return %[[result]] : i1
// CHECK-NEXT:  }


// CHECK:       func.func @setIntegerVariableValue(%[[vr:.*]]: i64, %[[value:.*]]: memref<?xi64>) -> i1 {
// CHECK-NEXT:      %[[default:.*]] = arith.constant false
// CHECK-NEXT:      cf.switch %[[vr]] : i64, [
// CHECK-DAG:           default: ^[[out:.*]](%[[default]] : i1),
// CHECK-DAG:           1: ^[[var0:.*]],
// CHECK-DAG:           2: ^[[var1:.*]],
// CHECK-DAG:           5: ^[[var2:.*]]
// CHECK-NEXT:  ]
// CHECK-NEXT:  ^[[var0]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<4xi64>
// CHECK-NEXT:      %[[expand:.*]] = memref.expand_shape %[[cast]] {{\[\[0, 1\]\]}} output_shape [2, 2] : memref<4xi64> into memref<2x2xi64>
// CHECK-NEXT:      %[[var0_result:.*]] = call @fmi3_setter_1(%[[expand]]) : (memref<2x2xi64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var0_result]] : i1)
// CHECK-NEXT:  ^[[var1]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<1xi64>
// CHECK-NEXT:      %[[collapse:.*]] = memref.collapse_shape %[[cast]] [] : memref<1xi64> into memref<i64>
// CHECK-NEXT:      %[[var0_result:.*]] = call @fmi3_setter_2(%[[collapse]]) : (memref<i64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var0_result]] : i1)
// CHECK-NEXT:  ^[[var2]]:
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[value]] : memref<?xi64> to memref<2xi64>
// CHECK-NEXT:      %[[var_result:.*]] = call @fmi3_setter_5(%[[cast]]) : (memref<2xi64>) -> i1
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[out]](%[[result:.*]]: i1):
// CHECK-NEXT:      return %[[result]] : i1
// CHECK-NEXT:  }

func.func @fmi3_getter_1(%arg0: memref<2x2xi64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_getter_2(%arg0: memref<i64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_getter_5(%arg0: memref<2xi64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}
func.func @fmi3_setter_1(%arg0: memref<2x2xi64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_2(%arg0: memref<i64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

func.func @fmi3_setter_5(%arg0: memref<2xi64>) -> i1 {
    %true = arith.constant true
    return %true : i1
}

fmi3.int_vars [1 : i32, 2 : i32, 5 : i32] {dim = [[2, 2], [], [2]]} : i64
