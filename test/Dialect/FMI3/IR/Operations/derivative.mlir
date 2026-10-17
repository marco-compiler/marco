// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// COM: Simple First Order System (2 states): Derivatives

// CHECK:       fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "x"(vr = 1, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "y"(vr = 2, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "der_x"(vr = 3, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "der_y"(vr = 4, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.derivative vr = 3 {derived_vr = 1 : i32}
// CHECK:       fmi3.derivative vr = 4 {derived_vr = 2 : i32}

bmodelica.model @Example_1 der = [<@x, @der_x>, <@y, @der_y>] {
  bmodelica.variable @x : !bmodelica.variable<!bmodelica.real>
  bmodelica.variable @y : !bmodelica.variable<!bmodelica.real>
  %0 = bmodelica.equation_template inductions = [] {
    %4 = bmodelica.constant #bmodelica<real 2.000000e+00> : !bmodelica.real
    %5 = bmodelica.variable.get @x : !bmodelica.real
    %6 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    %7 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
    bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %1 = bmodelica.equation_template inductions = [] {
    %4 = bmodelica.constant #bmodelica<real 4.000000e+00> : !bmodelica.real
    %5 = bmodelica.variable.get @y : !bmodelica.real
    %6 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    %7 = bmodelica.equation_side %4 : tuple<!bmodelica.real>
    bmodelica.equation_sides %6, %7 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %2 = bmodelica.equation_template inductions = [] {
    %4 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %5 = bmodelica.variable.get @der_x : !bmodelica.real
    %6 = bmodelica.variable.get @x : !bmodelica.real
    %7 = bmodelica.sub %4, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %8 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
    bmodelica.equation_sides %8, %9 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  %3 = bmodelica.equation_template inductions = [] {
    %4 = bmodelica.constant #bmodelica<real 1.000000e+00> : !bmodelica.real
    %5 = bmodelica.variable.get @der_y : !bmodelica.real
    %6 = bmodelica.variable.get @y : !bmodelica.real
    %7 = bmodelica.sub %4, %6 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    %8 = bmodelica.equation_side %5 : tuple<!bmodelica.real>
    %9 = bmodelica.equation_side %7 : tuple<!bmodelica.real>
    bmodelica.equation_sides %8, %9 : tuple<!bmodelica.real>, tuple<!bmodelica.real>
  }
  bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real>
  bmodelica.variable @der_y : !bmodelica.variable<!bmodelica.real>
  bmodelica.start @x {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @y {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_y {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_x {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.start @der_y {
    %4 = bmodelica.constant #bmodelica<real 0.000000e+00> : !bmodelica.real
    bmodelica.yield %4 : !bmodelica.real
  } {each = false, fixed = false, implicit = true}
  bmodelica.initial {
    bmodelica.scc {
      bmodelica.equation_instance %1, match = @y
    }
    bmodelica.scc {
      bmodelica.equation_instance %0, match = @x
    }
    bmodelica.scc {
      bmodelica.equation_instance %2, match = @der_x
    }
    bmodelica.scc {
      bmodelica.equation_instance %3, match = @der_y
    }
  }
  bmodelica.dynamic {
    bmodelica.scc {
      bmodelica.equation_instance %2, match = @der_x
    }
    bmodelica.scc {
      bmodelica.equation_instance %3, match = @der_y
    }
  }
}