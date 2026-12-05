// RUN: marco-opt %s --verify-diagnostics --modelica-conversion-preparation | FileCheck %s

// COM: The assertions within the equations are removed with a warning, while
// COM: the ones within the algorithms are kept. Only the functions called by
// COM: the models, directly or indirectly, are kept, not considering the String
// COM: variables of the models. The records having a constructor are kept,
// COM: while the other classes are removed.

// CHECK-NOT:   @Unused
// CHECK-NOT:   @Base
// CHECK-NOT:   @stringFunction
// CHECK-NOT:   @calledByAssertion
// CHECK-DAG:   modelica.record @R constructor @R.constructor
// CHECK-DAG:   modelica.function @f
// CHECK-DAG:   modelica.function @g
// CHECK-NOT:   @Unused
// CHECK-NOT:   @Base
// CHECK-NOT:   @stringFunction
// CHECK-NOT:   @calledByAssertion

// CHECK-LABEL: modelica.model @M
// CHECK:           modelica.equations {
// CHECK-NEXT:          modelica.equation {
// CHECK:               }
// CHECK-NEXT:          modelica.for_equation
// CHECK:               } do {
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.algorithm {
// CHECK-NEXT:          modelica.assert {

module {
  modelica.record @R constructor @R.constructor {
    modelica.variable @a : !modelica.real
  }
  modelica.record @Unused {
    modelica.variable @a : !modelica.real
  }
  modelica.package @Base {
  }
  modelica.function @R.constructor {
    modelica.variable input @a : !modelica.real
    modelica.variable output @r : !modelica.object<@R>
  }
  modelica.function @f {
    modelica.variable input @x : !modelica.real
    modelica.variable output @y : !modelica.real
    modelica.algorithm {
      modelica.assignment {
        %y = modelica.ref @y : !modelica.real
        %x = modelica.ref @x : !modelica.real
        %0 = modelica.call @g(%x) : (!modelica.real) -> !modelica.real
        modelica.assignment_sides %y = %0 : !modelica.real = !modelica.real
      }
    }
  }
  modelica.function @g {
    modelica.variable input @x : !modelica.real
    modelica.variable output @y : !modelica.real
  }
  modelica.function @stringFunction {
    modelica.variable output @s : !modelica.string
  }
  modelica.function @calledByAssertion {
    modelica.variable output @b : !modelica.bool
  }
  modelica.model @M {
    modelica.variable @s : !modelica.string {
      %0 = modelica.call @stringFunction() : () -> !modelica.string
      modelica.bind %0 : !modelica.string
    }
    modelica.variable @x : !modelica.real
    modelica.equations {
      // expected-warning @+1 {{assertions within equations are not supported, and are ignored}}
      modelica.assert {
        %0 = modelica.call @calledByAssertion() : () -> !modelica.bool
        %1 = modelica.constant #modelica<string "message"> : !modelica.string
        modelica.yield %0, %1 : !modelica.bool, !modelica.string
      }
      modelica.equation {
        %x = modelica.ref @x : !modelica.real
        %0 = modelica.constant #modelica<real 1.0> : !modelica.real
        %1 = modelica.call @f(%0) : (!modelica.real) -> !modelica.real
        %lhs = modelica.equation_side %x : tuple<!modelica.real>
        %rhs = modelica.equation_side %1 : tuple<!modelica.real>
        modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
      }
      modelica.for_equation %i : !modelica.int in {
        %0 = modelica.constant #modelica<array [1, 2]> : tensor<2x!modelica.int>
        modelica.yield %0 : tensor<2x!modelica.int>
      } do {
        // expected-warning @+1 {{assertions within equations are not supported, and are ignored}}
        modelica.assert {
          %0 = modelica.constant #modelica<bool true> : !modelica.bool
          %1 = modelica.constant #modelica<string "message"> : !modelica.string
          modelica.yield %0, %1 : !modelica.bool, !modelica.string
        }
      }
    }
    modelica.algorithm {
      modelica.assert {
        %0 = modelica.constant #modelica<bool true> : !modelica.bool
        %1 = modelica.constant #modelica<string "message"> : !modelica.string
        modelica.yield %0, %1 : !modelica.bool, !modelica.string
      }
    }
  }
}
