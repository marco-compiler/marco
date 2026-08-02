// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s


// COM: Scalar variable.
memref.global "private" constant @var : memref<f64> = dense<0.0>

// CHECK:       func.func @fmi3_getter(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:      %[[var:.*]] = memref.get_global @var : memref<f64>
// CHECK-NEXT:      memref.copy %[[var]], %[[arg0]] : memref<f64>
// CHECK-NEXT:      %[[cst:.*]] = arith.constant true
// CHECK-NEXT:      return %[[cst]] : i1
// CHECK-NEXT:  }

fmi3.variable_getter @fmi3_getter(%arg0: memref<f64>) -> i1 {
    %0 = fmi3.copy_from_variable 1 to = %arg0 {variable_type = memref<f64>} : memref<f64>
    fmi3.return %0 : i1
}

// COM: Vector variable.
memref.global "private" constant @var_0 : memref<2xf64> = dense<0.0>

// CHECK:       func.func @fmi3_getter_1(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:      %[[var:.*]] = memref.get_global @var_0 : memref<2xf64>
// CHECK-NEXT:      memref.copy %[[var]], %[[arg0]] : memref<2xf64>
// CHECK-NEXT:      %[[cst:.*]] = arith.constant true
// CHECK-NEXT:      return %[[cst]] : i1
// CHECK-NEXT:  }

fmi3.variable_getter @fmi3_getter_1(%arg0: memref<2xf64>) -> i1 {
    %0 = fmi3.copy_from_variable 2 to = %arg0 {variable_type = memref<2xf64>} : memref<2xf64>
    fmi3.return %0 : i1
}
