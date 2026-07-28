// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:       func.func @updateVariables(%[[vr:.*]]: i64) {
// CHECK-NEXT:      cf.switch %[[vr]] : i64, [
// CHECK-DAG:           default: ^[[out:.*]],
// CHECK-DAG:           1: ^[[var0:.*]]
// CHECK-NEXT:      ]
// CHECK-NEXT:  ^[[var0]]:
// CHECK-NEXT:      call @equation_2() : () -> ()
// CHECK-NEXT:      call @equation_5() : () -> ()
// CHECK-NEXT:      cf.br ^[[out]]
// CHECK-NEXT:  ^[[out]]:
// CHECK-NEXT:      return
// CHECK-NEXT:  }


fmi3.initial_dependent_computation 1 {
    fmi3.equation_call 3
    fmi3.equation_call 0
}
fmi3.initial_dependents [1 : i32] {initial_deps = [[3 : i32, 5 : i32]]}

 func.func @equation() {
    return
  }

  func.func @equation_0() {
    return
  }
  func.func @equation_1() {
    return
  }
  func.func @equation_2() {
    return
  }
  func.func @equation_3() {
    return
  }
  func.func @equation_4() {
    return
  }
  func.func @equation_5() {
    return
  }
