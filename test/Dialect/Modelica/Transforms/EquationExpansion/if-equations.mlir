// RUN: marco-opt %s --modelica-equation-expansion | FileCheck %s

// COM: The if-equations whose condition is known at compile time, also because
// COM: of the unrolling of the enclosing for-equations, are replaced by the
// COM: equations of the selected branch, if any. The other ones are kept, while
// COM: their branches are expanded, except for the for-equations.

// CHECK:       modelica.equations {

// COM: if useA then y = 1; else y = 2; end if;
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[y:.*]] = modelica.ref @y
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[y]]
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }

// COM: if not useA then y = 3; end if; for i in {2, 4} loop if i == 2 then x[i]
// COM: = 0; else x[i] = 1; end if; end for;
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[index:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[xi:.*]] = modelica.subscript %[[x]][%[[index]]]
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[xi]]
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[index:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:          %[[xi:.*]] = modelica.subscript %[[x]][%[[index]]]
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[xi]]
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }

// COM: if time > 1 then ... else z = 3; end if;
// CHECK-NEXT:      modelica.if_equation {
// CHECK-NEXT:          %[[time:.*]] = modelica.time
// CHECK:           } then {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[z:.*]] = modelica.ref @z
// CHECK-NEXT:              %[[value:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[z]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.for_equation %{{.*}} : !modelica.int in {
// CHECK-NEXT:              %[[range:.*]] = modelica.constant #modelica<array [1, 2]>
// CHECK-NEXT:              modelica.yield %[[range]]
// CHECK-NEXT:          } do {
// CHECK:               }
// CHECK:           } else {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[z:.*]] = modelica.ref @z
// CHECK-NEXT:              %[[value:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:              %[[LHS_SIDE:.*]] = modelica.equation_side %[[z]]
// CHECK-NEXT:              %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:              modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

modelica.model @M {
  modelica.variable parameter @useA : !modelica.bool {
    %0 = modelica.constant #modelica<bool true> : !modelica.bool
    modelica.bind %0 : !modelica.bool
  }
  modelica.variable @x : tensor<4x!modelica.real>
  modelica.variable @y : !modelica.real
  modelica.variable @z : !modelica.real
  modelica.equations {
    // COM: if useA then y = 1; else y = 2; end if;
    modelica.if_equation {
      %0 = modelica.ref @useA : !modelica.bool
      modelica.yield %0 : !modelica.bool
    } then {
      modelica.equation {
        %0 = modelica.ref @y : !modelica.real
        %1 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    } else {
      modelica.equation {
        %0 = modelica.ref @y : !modelica.real
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    // COM: if not useA then y = 3; end if;
    modelica.if_equation {
      %0 = modelica.ref @useA : !modelica.bool
      %1 = modelica.not %0 : (!modelica.bool) -> !modelica.bool
      modelica.yield %1 : !modelica.bool
    } then {
      modelica.equation {
        %0 = modelica.ref @y : !modelica.real
        %1 = modelica.constant #modelica<int 3> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    // COM: for i in {2, 4} loop if i == 2 then x[i] = 0; else x[i] = 1; end if;
    // COM: end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<array [2, 4]> : tensor<2x!modelica.int>
      modelica.yield %0 : tensor<2x!modelica.int>
    } do {
      modelica.if_equation {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        %1 = modelica.eq %i, %0 : (!modelica.int, !modelica.int) -> !modelica.bool
        modelica.yield %1 : !modelica.bool
      } then {
        modelica.equation {
          %0 = modelica.ref @x : tensor<4x!modelica.real>
          %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
          %2 = modelica.constant #modelica<int 0> : !modelica.int
          %lhs = modelica.equation_side %1 : tuple<!modelica.real>
          %rhs = modelica.equation_side %2 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      } else {
        modelica.equation {
          %0 = modelica.ref @x : tensor<4x!modelica.real>
          %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
          %2 = modelica.constant #modelica<int 1> : !modelica.int
          %lhs = modelica.equation_side %1 : tuple<!modelica.real>
          %rhs = modelica.equation_side %2 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      }
    }
    // COM: if time > 1 then
    // COM:   if useA then z = 1; else z = 2; end if;
    // COM:   for i in 1:2 loop x[i] = 0; end for;
    // COM: else
    // COM:   z = 3;
    // COM: end if;
    modelica.if_equation {
      %0 = modelica.time : !modelica.real
      %1 = modelica.constant #modelica<int 1> : !modelica.int
      %2 = modelica.gt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
      modelica.yield %2 : !modelica.bool
    } then {
      modelica.if_equation {
        %0 = modelica.ref @useA : !modelica.bool
        modelica.yield %0 : !modelica.bool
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
      modelica.for_equation %i : !modelica.int in {
        %0 = modelica.constant #modelica<array [1, 2]> : tensor<2x!modelica.int>
        modelica.yield %0 : tensor<2x!modelica.int>
      } do {
        modelica.equation {
          %0 = modelica.ref @x : tensor<4x!modelica.real>
          %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
          %2 = modelica.constant #modelica<int 0> : !modelica.int
          %lhs = modelica.equation_side %1 : tuple<!modelica.real>
          %rhs = modelica.equation_side %2 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      }
    } else {
      modelica.equation {
        %0 = modelica.ref @z : !modelica.real
        %1 = modelica.constant #modelica<int 3> : !modelica.int
        %lhs = modelica.equation_side %0 : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
  }
}
