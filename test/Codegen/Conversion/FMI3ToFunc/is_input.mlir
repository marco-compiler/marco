// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @isInput(%[[vr:.*]]: i64) -> i1 {
// CHECK-NEXT:      %[[var_result:.*]] = arith.constant true
// CHECK-NEXT:      %[[default:.*]] = arith.constant false
// CHECK-NEXT:      cf.switch %[[vr]] : i64, [
// CHECK-DAG:           default: ^[[out:.*]](%[[default]] : i1),
// CHECK-DAG:           1: ^[[var0:.*]],
// CHECK-DAG:           3: ^[[var1:.*]]
// CHECK-NEXT:  ]
// CHECK-NEXT:  ^[[var0]]:
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[var1]]:
// CHECK-NEXT:      cf.br ^[[out]](%[[var_result]] : i1)
// CHECK-NEXT:  ^[[out]](%[[result:.*]]: i1):
// CHECK-NEXT:      return %[[result]] : i1
// CHECK-NEXT:  }

fmi3.inputs [1 : i32, 3 : i32]
