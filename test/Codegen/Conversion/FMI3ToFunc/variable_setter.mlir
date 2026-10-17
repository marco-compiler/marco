// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// COM: Scalar variable.
memref.global "private" constant @var : memref<f64> = dense<0.0> {fmi3_var_name = "x"}

// CHECK:       func.func @fmi3_setter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:      %[[var:.*]] = memref.get_global @var : memref<f64>
// CHECK-NEXT:      memref.copy %[[arg0]], %[[var]] : memref<f64>
// CHECK-NEXT:      %[[cst:.*]] = arith.constant true
// CHECK-NEXT:      return %[[cst]] : i1
// CHECK-NEXT:  }

fmi3.variable "x"(vr = 1, causality = local, variability = continuous, type = f64, {dimensions = [], is_algebraic = true})

// COM: Vector variable.
memref.global "private" constant @var_0 : memref<2xf64> = dense<0.0>  {fmi3_var_name = "y"}

// CHECK:       func.func @fmi3_setter_2(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:      %[[var:.*]] = memref.get_global @var_0 : memref<2xf64>
// CHECK-NEXT:      memref.copy %[[arg0]], %[[var]] : memref<2xf64>
// CHECK-NEXT:      %[[cst:.*]] = arith.constant true
// CHECK-NEXT:      return %[[cst]] : i1
// CHECK-NEXT:  }

fmi3.variable "y"(vr = 2, causality = local, variability = continuous, type = f64, {dimensions = [2]})

// COM: Constant variable.
memref.global "private" constant @var_1 : memref<2xf64> = dense<0.0>  {fmi3_var_name = "n"}

// CHECK:       func.func @fmi3_setter_3(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:      %[[cst:.*]] = arith.constant false
// CHECK-NEXT:      return %[[cst]] : i1
// CHECK-NEXT:  }

fmi3.variable "n"(vr = 3, causality = parameter, variability = constant, type = f64, {dimensions = [2]})