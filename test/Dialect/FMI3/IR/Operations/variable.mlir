// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// COM: Simple Scalar Variable (algebraic variable, no start value)

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "x" vr = 1 causality = local variability = continuous {dimensions = [], is_algebraic = true} : f64
// CHECK-NOT:   fmi3.start vr = 1

bmodelica.model @Test {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    %0 = bmodelica.equation_template inductions = [] {
      %2 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
      %3 = bmodelica.variable.get @x : !bmodelica.real
      %4 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
      %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
      bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }
    bmodelica.start @x {
      %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
      bmodelica.yield %2 : !bmodelica.real
    } {each = false, fixed = false, implicit = true}
    bmodelica.initial {
      bmodelica.scc {
        bmodelica.equation_instance %0, match = @x
      }
    }
}

// -----

// COM: Simple First Order System: Getter, Setter

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "x" vr = 1 causality = local variability = continuous {dimensions = []} : f64
// CHECK-NOT:   fmi3.start vr = 1
// CHECK:       fmi3.variable_getter @fmi3_getter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 1, %[[arg0]] {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 1 {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "der_x" vr = 2 causality = local variability = continuous {dimensions = []} : f64
// CHECK-NOT:   fmi3.start vr = 2
// CHECK:       fmi3.variable_getter @fmi3_getter_2(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 2, %[[arg0]] {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_2(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 2 {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }

bmodelica.model @Example_1 der = [<@x, @der_x>] {
  bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
  %0 = bmodelica.equation_template inductions = [] {
    %2 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
    %3 = bmodelica.variable.get @x : !bmodelica.real
    %4 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
    %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
    bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %1 = bmodelica.equation_template inductions = [] {
    %2 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %3 = bmodelica.variable.get @der_x : !bmodelica.real
    %4 = bmodelica.variable.get @x : !bmodelica.real
    %5 = bmodelica.sub %2, %4 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %6 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
    %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @x
    }
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @der_x
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @der_x
    }
  }
}


// -----


// COM: Simple First Order System: Start value

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "x" vr = 1 causality = local variability = continuous {dimensions = [], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 1 {start_value = 0.000000e+00 : f64} : f64
// CHECK:       fmi3.variable_getter @fmi3_getter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 1, %[[arg0]] {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 1 {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "der_x" vr = 2 causality = local variability = continuous {dimensions = []} : f64
// CHECK-NOT:   fmi3.start vr = 2
// CHECK:       fmi3.variable_getter @fmi3_getter_2(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 2, %[[arg0]] {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_2(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 2 {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }

 bmodelica.model @Start der = [<@x, @der_x>] {
  bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = true}
  %0 = bmodelica.equation_template inductions = [] {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %3 = bmodelica.variable.get @x : !bmodelica.real
    %4 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
    %5 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
    bmodelica.equation_sides %4, %5 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %1 = bmodelica.equation_template inductions = [] {
    %2 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %3 = bmodelica.variable.get @der_x : !bmodelica.real
    %4 = bmodelica.variable.get @x : !bmodelica.real
    %5 = bmodelica.sub %2, %4 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %6 = bmodelica.equation_side %3 : tuple<!bmodelica.real>
    %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @der_x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %2 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %2 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @x
    }
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @der_x
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @der_x
    }
  }
}

// -----

// COM: Simple First Order System: Start value (using Array)
// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "n" vr = 1 causality = parameter variability = fixed {dimensions = [], is_exact_initial = true} : i64
// CHECK:       fmi3.start vr = 1 {start_value = 2 : i64} : i64
// CHECK:       fmi3.variable_getter @fmi3_getter_1(%[[arg0:.*]]: memref<i64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 1, %[[arg0]] {variable_type = memref<i64>} : memref<i64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_1(%[[arg0:.*]]: memref<i64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 1 {variable_type = memref<i64>} : memref<i64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "x0" vr = 2 causality = parameter variability = fixed {dimensions = [2], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 2 {start_value = dense<[2.000000e+00, 4.000000e+00]> : tensor<2xf64>} : f64
// CHECK:       fmi3.variable_getter @fmi3_getter_2(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 2, %[[arg0]] {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_2(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 2 {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "u" vr = 3 causality = parameter variability = fixed {dimensions = [2], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 3 {start_value = dense<1.000000e+00> : tensor<2xf64>} : f64
// CHECK:       fmi3.variable_getter @fmi3_getter_3(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 3, %[[arg0]] {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_3(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 3 {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "x" vr = 4 causality = local variability = continuous {dimensions = [2]} : f64
// CHECK-NOT:   fmi3.start vr = 4
// CHECK:       fmi3.variable_getter @fmi3_getter_4(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 4, %[[arg0]] {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_4(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 4 {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable "der_x" vr = 5 causality = local variability = continuous {dimensions = [2]} : f64
// CHECK-NOT:   fmi3.start vr = 5
// CHECK:       fmi3.variable_getter @fmi3_getter_5(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 5, %[[arg0]] {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_5(%[[arg0:.*]]: memref<2xf64>) -> i1 {
// CHECK-NEXT:  fmi3.global_write %[[arg0]], 5 {variable_type = memref<2xf64>} : memref<2xf64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }

bmodelica.model @Array der = [<@x, @der_x, {[0,1]}>] {
  bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
  bmodelica.variable @x0 : !bmodelica.variable<2x!bmodelica.real, parameter>
  bmodelica.variable @u : !bmodelica.variable<2x!bmodelica.real, parameter>
  bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real>
  bmodelica.start @n {
    %5 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    bmodelica.yield %5 : !bmodelica.int
  } {each = false, fixed = true}
  %0 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    %6 = bmodelica.variable.get @n : !bmodelica.int
    %7 = bmodelica.equation_side %6 : tuple<!bmodelica.int>
    %8 = bmodelica.equation_side %5 : tuple<!bmodelica.int>
    bmodelica.equation_sides %7, %8 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
  }
  bmodelica.start @x0 {
    %5 = bmodelica.constant #bmodelica.dense_real<[2.000000e+00, 4.000000e+00]> : tensor<2x!bmodelica.real>
    bmodelica.yield %5 : tensor<2x!bmodelica.real>
  } {each = false, fixed = true}
  %1 = bmodelica.equation_template inductions = [%arg0] {
    %5 = bmodelica.constant #bmodelica.dense_real<[2.000000e+00, 4.000000e+00]> : tensor<2x!bmodelica.real>
    %6 = bmodelica.variable.get @x0 : tensor<2x!bmodelica.real>
    %7 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %5[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.start @u {
    %5 = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 1.000000e+00]> : tensor<2x!bmodelica.real>
    bmodelica.yield %5 : tensor<2x!bmodelica.real>
  } {each = false, fixed = true}
  %2 = bmodelica.equation_template inductions = [%arg0] {
    %5 = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 1.000000e+00]> : tensor<2x!bmodelica.real>
    %6 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %7 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %5[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %3 = bmodelica.equation_template inductions = [%arg0] {
    %5 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %6 = bmodelica.variable.get @x0 : tensor<2x!bmodelica.real>
    %7 = bmodelica.tensor.extract %5[%arg0] : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %4 = bmodelica.equation_template inductions = [%arg0] {
    %5 = bmodelica.constant 1 : index
    %6 = bmodelica.constant 0 : index
    %7 = bmodelica.variable.get @der_x : tensor<2x!bmodelica.real>
    %8 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %9 = bmodelica.tensor.extract %8[%6] : tensor<2x!bmodelica.real>
    %10 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %11 = bmodelica.tensor.extract %10[%6] : tensor<2x!bmodelica.real>
    %12 = bmodelica.sub %9, %11 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %13 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %14 = bmodelica.tensor.extract %13[%5] : tensor<2x!bmodelica.real>
    %15 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %16 = bmodelica.tensor.extract %15[%5] : tensor<2x!bmodelica.real>
    %17 = bmodelica.sub %14, %16 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %18 = bmodelica.tensor.from_elements %12, %17 : !bmodelica.real, !bmodelica.real -> tensor<2x!bmodelica.real>
    %19 = bmodelica.tensor.extract %7[%arg0] : tensor<2x!bmodelica.real>
    %20 = bmodelica.tensor.extract %18[%arg0] : tensor<2x!bmodelica.real>
    %21 = bmodelica.equation_side %19 : tuple<!bmodelica.real>
    %22 = bmodelica.equation_side %20 : tuple<!bmodelica.real>
    bmodelica.equation_sides %21, %22 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<2x!bmodelica.real>
  bmodelica.start @x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %6 = bmodelica.tensor.broadcast %5 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %6 : tensor<2x!bmodelica.real>
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %6 = bmodelica.tensor.broadcast %5 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %6 : tensor<2x!bmodelica.real>
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %6 = bmodelica.tensor.broadcast %5 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %6 : tensor<2x!bmodelica.real>
  } {each = false, fixed = false, implicit = true}
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @n
    }
    bmodelica.scc {
      bmodelica.equation_instance %1, indices = {[0,1]}, match = <@x0, {[0,1]}>
    }
    bmodelica.scc {
      bmodelica.equation_instance %2, indices = {[0,1]}, match = <@u, {[0,1]}>
    }
    bmodelica.scc {
      bmodelica.equation_instance %3, indices = {[0,1]}, match = <@x, {[0,1]}>
    }
    bmodelica.scc {
      bmodelica.equation_instance %4, indices = {[0,1]}, match = <@der_x, {[0,1]}>
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %4, indices = {[0,1]}, match = <@der_x, {[0,1]}>
    }
  }
}

// -----
 
// COM: Getter, Setter for Constant (setter returns false)

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "a" vr = 1 causality = local variability = constant {dimensions = [], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 1 {start_value = 1.000000e+00 : f64} : f64
// CHECK:       fmi3.variable_getter @fmi3_getter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  fmi3.global_read 1, %[[arg0]] {variable_type = memref<f64>} : memref<f64>
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant true
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }
// CHECK:       fmi3.variable_setter @fmi3_setter_1(%[[arg0:.*]]: memref<f64>) -> i1 {
// CHECK-NEXT:  %[[res:.*]] = bmodelica.constant false
// CHECK-NEXT:  fmi3.return %[[res]] : i1
// CHECK-NEXT:  }


bmodelica.model @Start  {
  bmodelica.variable @a : !bmodelica.variable<!bmodelica.real, constant>
  bmodelica.start @a {
    %1 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    bmodelica.yield %1 : !bmodelica.real
  } {each = false, fixed = true}
  %0 = bmodelica.equation_template inductions = [] {
    %1 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %2 = bmodelica.variable.get @a : !bmodelica.real
    %3 = bmodelica.equation_side %2 : tuple<!bmodelica.real>
    %4 = bmodelica.equation_side %1 : tuple<!bmodelica.real>
    bmodelica.equation_sides %3, %4 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @a
    }
  }
}
