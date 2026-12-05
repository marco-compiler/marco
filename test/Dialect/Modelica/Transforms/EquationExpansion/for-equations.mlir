// RUN: marco-opt %s --modelica-equation-expansion | FileCheck %s

// COM: The for-equations over arithmetic progressions are kept, with their
// COM: range replaced by a range with positive step, also when the range
// COM: depends on parameters. The other ones are unrolled, as well as the ones
// COM: whose nested for-equations have a range depending on the induction
// COM: variable. The for-equations with an empty range are removed.

// CHECK:       modelica.equations {

// COM: for i in 1:n loop x[i] = 0; end for;
// CHECK-NEXT:      modelica.for_equation %[[i:.*]] : !modelica.int in {
// CHECK-NEXT:          %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[to:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:          %[[step:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[range:.*]] = modelica.range %[[from]] to %[[to]] step %[[step]] : (!modelica.int, !modelica.int, !modelica.int) -> tensor<3x!modelica.int>
// CHECK-NEXT:          modelica.yield %[[range]]
// CHECK-NEXT:      } do {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:              %{{.*}} = modelica.subscript %[[x]][%[[i]]]
// CHECK:               }
// CHECK-NEXT:      }

// COM: for i in {3, 2, 1} loop x[i] = 1; end for;
// CHECK-NEXT:      modelica.for_equation %{{.*}} : !modelica.int in {
// CHECK-NEXT:          %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[to:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:          %[[step:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[range:.*]] = modelica.range %[[from]] to %[[to]] step %[[step]]
// CHECK-NEXT:          modelica.yield %[[range]]
// CHECK-NEXT:      } do {
// CHECK-NEXT:          modelica.equation {
// CHECK:               }
// CHECK-NEXT:      }

// COM: for i in {1, 3} loop x[i] = i; end for;
// CHECK-NEXT:      modelica.for_equation %{{.*}} : !modelica.int in {
// CHECK-NEXT:          %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[to:.*]] = modelica.constant #modelica<int 3>
// CHECK-NEXT:          %[[step:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[range:.*]] = modelica.range %[[from]] to %[[to]] step %[[step]] : (!modelica.int, !modelica.int, !modelica.int) -> tensor<2x!modelica.int>
// CHECK-NEXT:          modelica.yield %[[range]]
// CHECK-NEXT:      } do {
// CHECK-NEXT:          modelica.equation {
// CHECK:               }
// CHECK-NEXT:      }

// COM: for i in {1, 2, 4} loop x[i] = i; end for;
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[index:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[xi:.*]] = modelica.subscript %[[x]][%[[index]]]
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[xi]]
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[index:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[xi:.*]] = modelica.subscript %[[x]][%[[index]]]
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[xi]]
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.equation {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[index:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:          %[[xi:.*]] = modelica.subscript %[[x]][%[[index]]]
// CHECK-NEXT:          %[[LHS_SIDE:.*]] = modelica.equation_side %[[xi]]
// CHECK-NEXT:          %[[value:.*]] = modelica.constant #modelica<int 4>
// CHECK-NEXT:          %[[RHS_SIDE:.*]] = modelica.equation_side %[[value]]
// CHECK-NEXT:          modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]
// CHECK-NEXT:      }

// COM: for i in 1:2 loop for j in 1:i loop y[i, j] = 0; end for; end for;
// CHECK-NEXT:      modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:          %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[to:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[step:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[range:.*]] = modelica.range %[[from]] to %[[to]] step %[[step]]
// CHECK-NEXT:          modelica.yield %[[range]]
// CHECK-NEXT:      } do {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[y:.*]] = modelica.ref @y
// CHECK-NEXT:              %[[i:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %{{.*}} = modelica.subscript %[[y]][%[[i]], %[[j]]]
// CHECK:               }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.for_equation %[[j:.*]] : !modelica.int in {
// CHECK-NEXT:          %[[from:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[to:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:          %[[step:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:          %[[range:.*]] = modelica.range %[[from]] to %[[to]] step %[[step]]
// CHECK-NEXT:          modelica.yield %[[range]]
// CHECK-NEXT:      } do {
// CHECK-NEXT:          modelica.equation {
// CHECK-NEXT:              %[[y:.*]] = modelica.ref @y
// CHECK-NEXT:              %[[i:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %{{.*}} = modelica.subscript %[[y]][%[[i]], %[[j]]]
// CHECK:               }
// CHECK-NEXT:      }

// COM: for i in 2:1 loop x[i] = 0; end for;
// CHECK-NEXT:  }

modelica.model @M {
  modelica.variable parameter @n : !modelica.int {
    %0 = modelica.constant #modelica<int 3> : !modelica.int
    modelica.bind %0 : !modelica.int
  }
  modelica.variable @x : tensor<4x!modelica.real>
  modelica.variable @y : tensor<3x3x!modelica.real>
  modelica.equations {
    // COM: for i in 1:n loop x[i] = 0; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      %n = modelica.ref @n : !modelica.int
      %1 = modelica.range %0 to %n : (!modelica.int, !modelica.int) -> tensor<?x!modelica.int>
      modelica.yield %1 : tensor<?x!modelica.int>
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
    // COM: for i in {3, 2, 1} loop x[i] = 1; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<array [3, 2, 1]> : tensor<3x!modelica.int>
      modelica.yield %0 : tensor<3x!modelica.int>
    } do {
      modelica.equation {
        %0 = modelica.ref @x : tensor<4x!modelica.real>
        %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
        %2 = modelica.constant #modelica<int 1> : !modelica.int
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %2 : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    // COM: for i in {1, 3} loop x[i] = i; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<array [1, 3]> : tensor<2x!modelica.int>
      modelica.yield %0 : tensor<2x!modelica.int>
    } do {
      modelica.equation {
        %0 = modelica.ref @x : tensor<4x!modelica.real>
        %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %i : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    // COM: for i in {1, 2, 4} loop x[i] = i; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<array [1, 2, 4]> : tensor<3x!modelica.int>
      modelica.yield %0 : tensor<3x!modelica.int>
    } do {
      modelica.equation {
        %0 = modelica.ref @x : tensor<4x!modelica.real>
        %1 = modelica.subscript %0[%i] : (tensor<4x!modelica.real>, !modelica.int) -> !modelica.real
        %lhs = modelica.equation_side %1 : tuple<!modelica.real>
        %rhs = modelica.equation_side %i : tuple<!modelica.int>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
      }
    }
    // COM: for i in 1:2 loop for j in 1:i loop y[i, j] = 0; end for; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<int 1> : !modelica.int
      %1 = modelica.constant #modelica<int 2> : !modelica.int
      %2 = modelica.range %0 to %1 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
      modelica.yield %2 : tensor<2x!modelica.int>
    } do {
      modelica.for_equation %j : !modelica.int in {
        %0 = modelica.constant #modelica<int 1> : !modelica.int
        %1 = modelica.range %0 to %i : (!modelica.int, !modelica.int) -> tensor<?x!modelica.int>
        modelica.yield %1 : tensor<?x!modelica.int>
      } do {
        modelica.equation {
          %0 = modelica.ref @y : tensor<3x3x!modelica.real>
          %1 = modelica.subscript %0[%i, %j] : (tensor<3x3x!modelica.real>, !modelica.int, !modelica.int) -> !modelica.real
          %2 = modelica.constant #modelica<int 0> : !modelica.int
          %lhs = modelica.equation_side %1 : tuple<!modelica.real>
          %rhs = modelica.equation_side %2 : tuple<!modelica.int>
          modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.int>
        }
      }
    }
    // COM: for i in 2:1 loop x[i] = 0; end for;
    modelica.for_equation %i : !modelica.int in {
      %0 = modelica.constant #modelica<array []> : tensor<0x!modelica.int>
      modelica.yield %0 : tensor<0x!modelica.int>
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
  }
}
