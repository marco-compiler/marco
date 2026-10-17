// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// COM: Simple First Order System: Float_vars, Integer_vars
// CHECK:       fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f32, {dimensions = []})
// CHECK:       fmi3.variable "n"(vr = 1, causality = parameter, variability = fixed, type = i32, {dimensions = [], is_exact_initial = true})
// CHECK:       fmi3.variable "x0"(vr = 2, causality = parameter, variability = fixed, type = f32, {dimensions = [2], is_exact_initial = true})
// CHECK:       fmi3.variable "u"(vr = 3, causality = parameter, variability = fixed, type = f32, {dimensions = [2], is_exact_initial = true})
// CHECK:       fmi3.variable "x"(vr = 4, causality = local, variability = continuous, type = f32, {dimensions = [2]})
// CHECK:       fmi3.variable "test"(vr = 5, causality = parameter, variability = fixed, type = i1, {dimensions = [], is_exact_initial = true})
// CHECK:       fmi3.variable "der_x"(vr = 6, causality = local, variability = continuous, type = f32, {dimensions = [2]})
// CHECK:       fmi3.float_vars [2 : i32, 3 : i32, 4 : i32, 6 : i32] {dim = {{\[\[}}2], [2], [2], [2]]} : f32
// CHECK:       fmi3.int_vars [1 : i32] {dim = {{\[\[}}]]} : i32
// CHECK:       fmi3.bool_vars [5 : i32] {dim = {{\[\[}}]]} : i1

module attributes {dlti.dl_spec = #dlti.dl_spec<!bmodelica.int = ["size", 32], !bmodelica.real = ["size", 32]>}{
  bmodelica.model @Array der = [<@x, @der_x, {[0,1]}>] {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @x0 : !bmodelica.variable<2x!bmodelica.real, parameter>
    bmodelica.variable @u : !bmodelica.variable<2x!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<2x!bmodelica.real>
    bmodelica.variable @test : !bmodelica.variable<!bmodelica.bool, parameter>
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
    bmodelica.start @test {
      %6 = bmodelica.constant #bmodelica<bool true> : !bmodelica.bool
      bmodelica.yield %6 : !bmodelica.bool
    } {each = false, fixed = true}
    %3 = bmodelica.equation_template inductions = [] {
      %6 = bmodelica.constant #bmodelica<bool true> : !bmodelica.bool
      %7 = bmodelica.variable.get @test : !bmodelica.bool
      %8 = bmodelica.equation_side %7 : tuple<!bmodelica.bool>
      %9 = bmodelica.equation_side %6 : tuple<!bmodelica.bool>
      bmodelica.equation_sides %8, %9 : tuple<!bmodelica.bool>, tuple<!bmodelica.bool>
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
        bmodelica.equation_instance %3, match = @test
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
}

// -----

// COM: Simple First Order System: Float_vars, Integer_vars
// CHECK:       fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f32, {dimensions = []})
// CHECK:       fmi3.variable "n"(vr = 1, causality = parameter, variability = fixed, type = i32, {dimensions = [], is_exact_initial = true})
// CHECK:       fmi3.variable "a"(vr = 2, causality = parameter, variability = fixed, type = i32, {dimensions = [2], is_exact_initial = true})
// CHECK:       fmi3.variable "x0"(vr = 3, causality = parameter, variability = fixed, type = f32, {dimensions = [], is_exact_initial = true})
// CHECK:       fmi3.variable "x"(vr = 4, causality = local, variability = continuous, type = f32, {dimensions = [], is_algebraic = true})
// CHECK:       fmi3.variable "test"(vr = 5, causality = parameter, variability = fixed, type = i1, {dimensions = [2], is_exact_initial = true})
// CHECK:       fmi3.float_vars [3 : i32, 4 : i32] {dim = {{\[\[}}], []]} : f32
// CHECK:       fmi3.int_vars [1 : i32, 2 : i32] {dim = {{\[\[}}], [2]]} : i32
// CHECK:       fmi3.bool_vars [5 : i32] {dim = {{\[\[}}2]]} : i1

module attributes {dlti.dl_spec = #dlti.dl_spec<!bmodelica.int = ["size", 32], !bmodelica.real = ["size", 32]>}{
  bmodelica.model @Array  {
    bmodelica.variable @n : !bmodelica.variable<!bmodelica.int, parameter>
    bmodelica.variable @a : !bmodelica.variable<2x!bmodelica.int, parameter>
    bmodelica.variable @x0 : !bmodelica.variable<!bmodelica.real, parameter>
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
    bmodelica.variable @test : !bmodelica.variable<2x!bmodelica.bool, parameter>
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
    bmodelica.start @a {
      %5 = bmodelica.constant #bmodelica.dense_int<[5, 5]> : tensor<2x!bmodelica.int> 
      bmodelica.yield %5 : tensor<2x!bmodelica.int>
    } {each = false, fixed = true}
    %1 = bmodelica.equation_template inductions = [%arg0] {
      %5 = bmodelica.constant #bmodelica.dense_int<[5, 5]> : tensor<2x!bmodelica.int> 
      %6 = bmodelica.variable.get @a : tensor<2x!bmodelica.int>
      %7 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.int>
      %8 = bmodelica.tensor.extract %5[%arg0] : tensor<2x!bmodelica.int>
      %9 = bmodelica.equation_side %7 : tuple<!bmodelica.int>
      %10 = bmodelica.equation_side %8 : tuple<!bmodelica.int>
      bmodelica.equation_sides %9, %10 : tuple<!bmodelica.int>, tuple<!bmodelica.int>
    }
    bmodelica.start @x0 {
      %5 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
      bmodelica.yield %5 : !bmodelica.real
    } {each = false, fixed = true}
    %2 = bmodelica.equation_template inductions = [] {
      %5 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
      %6 = bmodelica.variable.get @x0 : !bmodelica.real
      %7 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
      %8 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
      bmodelica.equation_sides %7, %8 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }
    bmodelica.start @test {
      %5 = bmodelica.constant #bmodelica.dense_bool<[true, false]> : tensor<2x!bmodelica.bool>
      bmodelica.yield %5 : tensor<2x!bmodelica.bool>
    } {each = false, fixed = true}
    %3 = bmodelica.equation_template inductions = [%arg0] {
      %5 = bmodelica.constant #bmodelica.dense_bool<[true, false]> : tensor<2x!bmodelica.bool>
      %6 = bmodelica.variable.get @test : tensor<2x!bmodelica.bool>
      %7 = bmodelica.tensor.extract %6[%arg0] : tensor<2x!bmodelica.bool>
      %8 = bmodelica.tensor.extract %5[%arg0] : tensor<2x!bmodelica.bool>
      %9 = bmodelica.equation_side %7 : tuple<!bmodelica.bool>
      %10 = bmodelica.equation_side %8 : tuple<!bmodelica.bool>
      bmodelica.equation_sides %9, %10 : tuple<!bmodelica.bool>, tuple<!bmodelica.bool>
    }
    %4 = bmodelica.equation_template inductions = [] {
      %5 = bmodelica.variable.get @x : !bmodelica.real
      %6 = bmodelica.variable.get @x0 : !bmodelica.real
      %7 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
      %8 = bmodelica.equation_side %6 : tuple<!bmodelica.real>
      bmodelica.equation_sides %7, %8 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
    }
    bmodelica.start @x {
      %5 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
      bmodelica.yield %5 : !bmodelica.real
    } {each = false, fixed = false, implicit = true}
    bmodelica.initial {
      bmodelica.scc {
        bmodelica.equation_instance %0, match = @n
      }
      bmodelica.scc {
        bmodelica.equation_instance %1, indices = {[0,1]}, match = <@a, {[0,1]}>
      }
      bmodelica.scc {
        bmodelica.equation_instance %2, match = @x0
      }
      bmodelica.scc {
        bmodelica.equation_instance %3, indices = {[0,1]}, match = <@test, {[0,1]}>
      }
      bmodelica.scc {
        bmodelica.equation_instance %4, match = @x
      }
    }
  }
}