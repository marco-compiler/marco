// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "x" vr = 1 causality = local variability = continuous {dimensions = [], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 1 {start_value = 0.000000e+00 : f64} : f64
// CHECK:       fmi3.variable "der_x" vr = 2 causality = local variability = continuous {dimensions = []} : f64
// CHECK-NOT:   fmi3.start vr = 2
// CHECK:       fmi3.unknowns [2 : i32]
// CHECK:       fmi3.initial_dep vr = 2 {initial_deps = [1 : i32]}
// CHECK:       fmi3.initial_dependent_computation 0 {
// CHECK-NEXT:    fmi3.variable_update "der_x" indices = {}
// CHECK-NEXT:  }
// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-NEXT:    fmi3.variable_update "der_x" indices = {}
// CHECK-NEXT:  }
// CHECK:       fmi3.initial_dependents [0 : i32, 1 : i32]
// CHECK:       fmi3.dynamic_dep vr = 2 {dynamic_deps = [1 : i32]}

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

// COM: Simple First Order System (2 states)

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "a" vr = 1 causality = parameter variability = fixed {dimensions = [], is_exact_initial = true} : i64
// CHECK:       fmi3.start vr = 1
// CHECK:       fmi3.variable "x" vr = 2 causality = local variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "y" vr = 3 causality = local variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "der_x" vr = 4 causality = local variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "der_y" vr = 5 causality = local variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.unknowns [2 : i32, 3 : i32, 4 : i32, 5 : i32]
// CHECK:       fmi3.initial_dep vr = 2 {initial_deps = []}
// CHECK:       fmi3.initial_dep vr = 3 {initial_deps = [1 : i32]}
// CHECK:       fmi3.initial_dep vr = 4 {initial_deps = []}
// CHECK:       fmi3.initial_dep vr = 5 {initial_deps = [1 : i32]}

// CHECK:       fmi3.initial_dependent_computation 0 {
// CHECK-DAG:    fmi3.variable_update "y" indices = {}
// CHECK-DAG:    fmi3.variable_update "der_y" indices = {}
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {}
// CHECK:       }
// CHECK:       fmi3.initial_dependent_computation 1 {
// CHECK-DAG:    fmi3.variable_update "y" indices = {}
// CHECK-DAG:    fmi3.variable_update "der_y" indices = {}
// CHECK:        }
// CHECK:       fmi3.initial_dependent_computation 2 {
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {}
// CHECK:       }
// CHECK:       fmi3.initial_dependent_computation 3 {
// CHECK-DAG:    fmi3.variable_update "der_y" indices = {}
// CHECK:       }
// CHECK:       fmi3.initial_dependents [0 : i32, 1 : i32, 2 : i32, 3 : i32]
// CHECK:       fmi3.dynamic_dep vr = 4 {dynamic_deps = [2 : i32]}
// CHECK:       fmi3.dynamic_dep vr = 5 {dynamic_deps = [3 : i32]}

bmodelica.model @Example_1 der = [<@x, @der_x>, <@y, @der_y>] {
  bmodelica.variable @a : !bmodelica.variable<!bmodelica.int, parameter>
  bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
  bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @a {
    %5 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    bmodelica.yield %5 : !bmodelica.int
  } {each = false, fixed = true}
  %0 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    %6 = bmodelica.variable.get @a : !bmodelica.int
    %7 = bmodelica.equation_side %6 : tuple<!bmodelica.int>
    %8 = bmodelica.equation_side %5 : tuple<!bmodelica.int>
    bmodelica.equation_sides %7, %8 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
  }
  %1 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
    %6 = bmodelica.variable.get @x : !bmodelica.real
    %7 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
    %8 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    bmodelica.equation_sides %7, %8 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %2 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.variable.get @y : !bmodelica.real
    %6 = bmodelica.variable.get @a : !bmodelica.int
    %7 = bmodelica.variable.get @a : !bmodelica.int
    %8 = bmodelica.mul %6, %7 : !bmodelica.int, !bmodelica.int -> !bmodelica.int
    %9 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.int>
    bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.int>
  }
  %3 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %6 = bmodelica.variable.get @der_x : !bmodelica.real
    %7 = bmodelica.variable.get @x : !bmodelica.real
    %8 = bmodelica.sub %5, %7 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %9 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    bmodelica.equation_sides %9, %10 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %4 = bmodelica.equation_template inductions = [] {
    %5 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %6 = bmodelica.variable.get @der_y : !bmodelica.real
    %7 = bmodelica.variable.get @a : !bmodelica.int
    %8 = bmodelica.variable.get @y : !bmodelica.real
    %9 = bmodelica.mul %7, %8 : !bmodelica.int, !bmodelica.real -> !bmodelica.real
    %10 = bmodelica.sub %5, %9 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %11 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
    %12 = bmodelica.equation_side %10 : tuple<!bmodelica.real>
    bmodelica.equation_sides %11, %12 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
  bmodelica.variable @der_y : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @y {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_y {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_y {
    %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %5 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @a
    }
    bmodelica.scc {
      bmodelica.equation_instance %2, match = @y
    }
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @x
    }
    bmodelica.scc {
      bmodelica.equation_instance %3, match = @der_x
    }
    bmodelica.scc {
      bmodelica.equation_instance %4, match = @der_y
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %3, match = @der_x
    }
    bmodelica.scc {
      bmodelica.equation_instance %4, match = @der_y
    }
  }
}

// -----

// COM: Simple First Order System (array)

// CHECK:       fmi3.variable "time" vr = 0 causality = independent variability = continuous {dimensions = []} : f64
// CHECK:       fmi3.variable "n" vr = 1 causality = parameter variability = fixed {dimensions = [], is_exact_initial = true} : i64
// CHECK:       fmi3.start vr = 1
// CHECK:       fmi3.variable "x0" vr = 2 causality = parameter variability = fixed {dimensions = [2], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 2
// CHECK:       fmi3.variable "u" vr = 3 causality = parameter variability = fixed {dimensions = [2], is_exact_initial = true} : f64
// CHECK:       fmi3.start vr = 3
// CHECK:       fmi3.variable "x" vr = 4 causality = local variability = continuous {dimensions = [2]} : f64
// CHECK:       fmi3.variable "der_x" vr = 5 causality = local variability = continuous {dimensions = [2]} : f64
// CHECK:       fmi3.unknowns [4 : i32, 5 : i32]
// CHECK:       fmi3.initial_dep vr = 4 {initial_deps = [2 : i32]}
// CHECK:       fmi3.initial_dep vr = 5 {initial_deps = [3 : i32, 2 : i32]}

// CHECK:       fmi3.initial_dependent_computation 0 {
// CHECK-DAG:    fmi3.variable_update "x" indices = {[0,1]}
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {[0,1]}
// CHECK:       }
// CHECK:       fmi3.initial_dependent_computation 2 {
// CHECK-DAG:    fmi3.variable_update "x" indices = {[0,1]}
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {[0,1]}
// CHECK:       }
// CHECK:       fmi3.initial_dependent_computation 3 {
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {[0,1]}
// CHECK:       }
// CHECK:       fmi3.initial_dependent_computation 4 {
// CHECK-DAG:    fmi3.variable_update "der_x" indices = {[0,1]}
// CHECK:       }
// CHECK:       fmi3.initial_dependents [0 : i32, 2 : i32, 3 : i32, 4 : i32] 
// CHECK:       fmi3.dynamic_dep vr = 5 {dynamic_deps = [4 : i32]}

bmodelica.model @Array der = [<@x, @der_x, {[0,1]}>] {
  bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
  bmodelica.variable @x0 : !bmodelica.variable<2x!bmodelica.real, parameter>
  bmodelica.variable @u : !bmodelica.variable<2x!bmodelica.real, parameter>
  bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real>
  bmodelica.start @n {
    %6 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    bmodelica.yield %6 : !bmodelica.int
  } {each = false, fixed = true}
  %0 = bmodelica.equation_template inductions = [] {
    %6 = bmodelica.constant #bmodelica<int 2> : !bmodelica.int
    %7 = bmodelica.variable.get @n : !bmodelica.int
    %8 = bmodelica.equation_side %7 : tuple<!bmodelica.int>
    %9 = bmodelica.equation_side %6 : tuple<!bmodelica.int>
    bmodelica.equation_sides %8, %9 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
  }
  bmodelica.start @x0 {
    %6 = bmodelica.constant #bmodelica.dense_real<[2.000000e+00, 4.000000e+00]> : tensor<2x!bmodelica.real>
    bmodelica.yield %6 : tensor<2x!bmodelica.real>
  } {each = false, fixed = true}
  %1 = bmodelica.equation_template inductions = [%arg0] {
    %6 = bmodelica.constant #bmodelica.dense_real<[2.000000e+00, 4.000000e+00]> : tensor<2x!bmodelica.real>
    %7 = bmodelica.variable.get @x0 : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %7[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    %11 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
    bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.start @u {
    %6 = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 1.000000e+00]> : tensor<2x!bmodelica.real>
    bmodelica.yield %6 : tensor<2x!bmodelica.real>
  } {each = false, fixed = true}
  %2 = bmodelica.equation_template inductions = [%arg0] {
    %6 = bmodelica.constant #bmodelica.dense_real<[1.000000e+00, 1.000000e+00]> : tensor<2x!bmodelica.real>
    %7 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %7[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    %11 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
    bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %4 = bmodelica.equation_template inductions = [%arg0] {
    %6 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %7 = bmodelica.variable.get @x0 : tensor<2x!bmodelica.real>
    %8 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.real>
    %9 = bmodelica.tensor.extract %7[%arg0] : tensor<2x!bmodelica.real>
    %10 = bmodelica.equation_side %8 : tuple<!bmodelica.real>
    %11 = bmodelica.equation_side %9 : tuple<!bmodelica.real>
    bmodelica.equation_sides %10, %11 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %5 = bmodelica.equation_template inductions = [%arg0] {
    %6 = bmodelica.constant 1 : index
    %7 = bmodelica.constant 0 : index
    %8 = bmodelica.variable.get @der_x : tensor<2x!bmodelica.real>
    %9 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %10 = bmodelica.tensor.extract %9[%7] : tensor<2x!bmodelica.real>
    %11 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %12 = bmodelica.tensor.extract %11[%7] : tensor<2x!bmodelica.real>
    %13 = bmodelica.sub %10, %12 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %14 = bmodelica.variable.get @u : tensor<2x!bmodelica.real>
    %15 = bmodelica.tensor.extract %14[%6] : tensor<2x!bmodelica.real>
    %16 = bmodelica.variable.get @x : tensor<2x!bmodelica.real>
    %17 = bmodelica.tensor.extract %16[%6] : tensor<2x!bmodelica.real>
    %18 = bmodelica.sub %15, %17 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %19 = bmodelica.tensor.from_elements %13, %18 : !bmodelica.real, !bmodelica.real -> tensor<2x!bmodelica.real>
    %20 = bmodelica.tensor.extract %8[%arg0] : tensor<2x!bmodelica.real>
    %21 = bmodelica.tensor.extract %19[%arg0] : tensor<2x!bmodelica.real>
    %22 = bmodelica.equation_side %20 : tuple<!bmodelica.real>
    %23 = bmodelica.equation_side %21 : tuple<!bmodelica.real>
    bmodelica.equation_sides %22, %23 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<2x!bmodelica.real>
  bmodelica.start @x {
    %6 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %7 = bmodelica.tensor.broadcast %6 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %7 : tensor<2x!bmodelica.real>
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %6 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %7 = bmodelica.tensor.broadcast %6 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %7 : tensor<2x!bmodelica.real>
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %6 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    %7 = bmodelica.tensor.broadcast %6 : !bmodelica.real -> tensor<2x!bmodelica.real>
    bmodelica.yield %7 : tensor<2x!bmodelica.real>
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
      bmodelica.equation_instance %4, indices = {[0,1]}, match = <@x, {[0,1]}>
    }
    bmodelica.scc {
      bmodelica.equation_instance %5, indices = {[0,1]}, match = <@der_x, {[0,1]}>
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %5, indices = {[0,1]}, match = <@der_x, {[0,1]}>
    }
  }
}