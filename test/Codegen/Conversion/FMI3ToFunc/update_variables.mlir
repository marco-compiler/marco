// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s


// COM: Only one condition

// CHECK:       func.func @updateVariables(%[[arg:.*]]: memref<?xi1>) {
// CHECK-NEXT:    %[[i0:.*]] = arith.constant 1 : index
// CHECK-NEXT:    %[[val0:.*]] = memref.load %[[arg]][%[[i0]]] : memref<?xi1>
// CHECK-NEXT:    scf.if %[[val0]] {
// CHECK-NEXT:      call @equation_2() : () -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[i1:.*]] = arith.constant 1 : index
// CHECK-NEXT:    %[[val1:.*]] = memref.load %[[arg]][%[[i1]]] : memref<?xi1>
// CHECK-NEXT:    scf.if %[[val1]] {
// CHECK-NEXT:      call @equation_5() : () -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:   }


fmi3.update_ic {
  fmi3.update_condition_list [1 : i32] {
    fmi3.equation_call "equation_2" indices = {}
  }
  fmi3.update_condition_list [1 : i32] {
    fmi3.equation_call "equation_5" indices = {}
  }
}

func.func @equation_2() {
  return
}
func.func @equation_5() {
  return
}

// -----

// COM: More conditions


// CHECK:       func.func @updateVariables(%[[arg:.*]]: memref<?xi1>) {
// CHECK-NEXT:    %[[i0:.*]] = arith.constant 1 : index
// CHECK-NEXT:    %[[val0:.*]] = memref.load %[[arg]][%[[i0]]] : memref<?xi1>
// CHECK-NEXT:    %[[i1:.*]] = arith.constant 2 : index
// CHECK-NEXT:    %[[val1:.*]] = memref.load %[[arg]][%[[i1]]] : memref<?xi1>
// CHECK-NEXT:    %[[comp:.*]] = arith.ori %[[val0]], %[[val1]] : i1
// CHECK-NEXT:    scf.if %[[comp]] {
// CHECK-NEXT:      call @equation_2() : () -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[i2:.*]] = arith.constant 1 : index
// CHECK-NEXT:    %[[val2:.*]] = memref.load %[[arg]][%[[i2]]] : memref<?xi1>
// CHECK-NEXT:    %[[i3:.*]] = arith.constant 3 : index
// CHECK-NEXT:    %[[val3:.*]] = memref.load %[[arg]][%[[i3]]] : memref<?xi1>
// CHECK-NEXT:    %[[comp1:.*]] = arith.ori %[[val2]], %[[val3]] : i1
// CHECK-NEXT:    %[[i4:.*]] = arith.constant 4 : index
// CHECK-NEXT:    %[[val4:.*]] = memref.load %[[arg]][%[[i4]]] : memref<?xi1>
// CHECK-NEXT:    %[[comp2:.*]] = arith.ori %[[comp1]], %[[val4]] : i1
// CHECK-NEXT:    scf.if %[[comp2]] {
// CHECK-NEXT:      call @equation_5() : () -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:   }


fmi3.update_ic {
  fmi3.update_condition_list [1 : i32, 2 : i32] {
    fmi3.equation_call "equation_2" indices = {}
  }
  fmi3.update_condition_list [1 : i32, 3 : i32, 4 : i32] {
    fmi3.equation_call "equation_5" indices = {}
  }
}

func.func @equation_2() {
  return
}
func.func @equation_5() {
  return
}
