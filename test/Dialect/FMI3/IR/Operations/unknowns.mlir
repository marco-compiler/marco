// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// COM: Simple First Order System: Unknowns

// CHECK:       fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "x"(vr = 1, causality = local, variability = continuous, type = f64, {dimensions = [], is_exact_initial = true})
// CHECK:       fmi3.start vr = 1 {start_value = 0.000000e+00 : f64, type = f64}
// CHECK:       fmi3.variable "der_x"(vr = 2, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK-NOT:   fmi3.start vr = 2
// CHECK:       fmi3.unknowns [2 : i32]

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

// COM: Simple First Order System

// CHECK:       fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f64, {dimensions = []})
// CHECK:       fmi3.variable "x"(vr = 1, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK-NOT:   fmi3.start vr = 1
// CHECK:       fmi3.variable "der_x"(vr = 2, causality = local, variability = continuous, type = f64, {dimensions = []})
// CHECK-NOT:   fmi3.start vr = 2
// CHECK:       fmi3.unknowns [1 : i32, 2 : i32]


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
