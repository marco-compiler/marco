// RUN: marco-opt %s --modelica-if-equation-to-expression | FileCheck %s

// COM: The equations of the branches of the if-equations are merged pairwise
// COM: into equations whose sides are if-expressions, after the nested
// COM: if-equations have been merged. The values of both branches are computed
// COM: within the merged equation, and the if-expressions have the most generic
// COM: type of the selected values.

// CHECK:       modelica.equations {

// COM: x = if time > 1 then y else 2 * y;
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[time:.*]] = modelica.time
// CHECK-NEXT:          %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[condition:.*]] = modelica.gt %[[time]], %[[one]]
// CHECK-NEXT:          %[[x1:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[y1:.*]] = modelica.ref @y
// CHECK-NEXT:          %[[x2:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[y2:.*]] = modelica.ref @y
// CHECK-NEXT:          %[[mul:.*]] = modelica.mul %[[two]], %[[y2]]
// CHECK-NEXT:          %[[lhs:.*]] = modelica.if_expr %[[condition]] : !modelica.real {
// CHECK-NEXT:              modelica.yield %[[x1]]
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[x2]]
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[rhs:.*]] = modelica.if_expr %[[condition]] : !modelica.real {
// CHECK-NEXT:              modelica.yield %[[y1]]
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[mul]]
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[lhs]]
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[rhs]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }

// COM: z = if time > 1 then (if time > 2 then 1 else 2) else 3.0;
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[time:.*]] = modelica.time
// CHECK-NEXT:          %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[outer:.*]] = modelica.gt %[[time]], %[[one]]
// CHECK-NEXT:          %[[time:.*]] = modelica.time
// CHECK-NEXT:          %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[inner:.*]] = modelica.gt %[[time]], %[[two]]
// CHECK-NEXT:          %[[z1:.*]] = modelica.ref @z
// CHECK-NEXT:          %[[v1:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[z2:.*]] = modelica.ref @z
// CHECK-NEXT:          %[[v2:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[innerLhs:.*]] = modelica.if_expr %[[inner]] : !modelica.real {
// CHECK-NEXT:              modelica.yield %[[z1]]
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[z2]]
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[innerRhs:.*]] = modelica.if_expr %[[inner]] : !modelica.int {
// CHECK-NEXT:              modelica.yield %[[v1]]
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[v2]]
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[z3:.*]] = modelica.ref @z
// CHECK-NEXT:          %[[v3:.*]] = modelica.constant #modelica<real 3.000000e+00>
// CHECK-NEXT:          %[[lhs:.*]] = modelica.if_expr %[[outer]] : !modelica.real {
// CHECK-NEXT:              modelica.yield %[[innerLhs]]
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[z3]]
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[rhs:.*]] = modelica.if_expr %[[outer]] : !modelica.real {
// CHECK-NEXT:              modelica.yield %[[innerRhs]] : !modelica.int
// CHECK-NEXT:          } else {
// CHECK-NEXT:              modelica.yield %[[v3]] : !modelica.real
// CHECK-NEXT:          }
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[lhs]]
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[rhs]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }
// CHECK-NEXT:  }

modelica.model @M {
  modelica.variable @x : !modelica.real
  modelica.variable @y : !modelica.real
  modelica.variable @z : !modelica.real
  modelica.equations {
    // COM: if time > 1 then
    // COM:   x = y;
    // COM:   if time > 2 then z = 1; else z = 2; end if;
    // COM: else
    // COM:   x = 2 * y;
    // COM:   z = 3.0;
    // COM: end if;
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.ref @y : !modelica.real
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
      modelica.if_equation {
        %0 = modelica.time : !modelica.real
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
        modelica.yield %2 : !modelica.bool
      } then {
        modelica.equation {
          %0 = modelica.ref @z : !modelica.real
          %1 = modelica.constant #modelica<int 1> : !modelica.int
          %lhs = modelica.equation_side %0 : tuple<!modelica.real>
          %rhs = modelica.equation_side %1 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      } else {
        modelica.equation {
          %0 = modelica.ref @z : !modelica.real
          %1 = modelica.constant #modelica<int 2> : !modelica.int
          %lhs = modelica.equation_side %0 : tuple<!modelica.real>
          %rhs = modelica.equation_side %1 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      }
    } else {
      modelica.equation {
        %0 = modelica.ref @x : !modelica.real
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.ref @y : !modelica.real
        %3 = modelica.mul %1, %2 : (!modelica.int, !modelica.real) -> !modelica.real
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %3 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
      modelica.equation {
        %0 = modelica.ref @z : !modelica.real
        %1 = modelica.constant #modelica<real 3.0> : !modelica.real
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
    }
  }
}
