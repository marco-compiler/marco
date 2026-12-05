// RUN: marco-opt %s --modelica-flattening | FileCheck %s

// COM: The members of the records built by selections and arrays are taken from
// COM: the records they are built from, the arrays of instances of records used
// COM: as values are built element by element, and the elements of the
// COM: top-level records keep their causality.
// COM:
// COM: record C
// COM:   Real re;
// COM:   Real im;
// COM: end C;
// COM: function first
// COM:   input C c[:];
// COM:   output Real s;
// COM: algorithm
// COM:   s := c[1].re;
// COM: end first;
// COM: model M
// COM:   input C u;
// COM:   C a[2];
// COM:   Real s;
// COM: equation
// COM:   a = if time < 1 then {C(1, 2), C(3, 4)} else {u, u};
// COM:   s = first(a);
// COM: end M;

// CHECK:       modelica.model @M {
// CHECK-NEXT:      modelica.variable input @u.re : !modelica.real
// CHECK-NEXT:      modelica.variable input @u.im : !modelica.real
// CHECK-NEXT:      modelica.variable @a.re : tensor<2x!modelica.real>
// CHECK-NEXT:      modelica.variable @a.im : tensor<2x!modelica.real>

// CHECK:           %[[condition:.*]] = modelica.lt
// CHECK-NEXT:      %[[a_re:.*]] = modelica.ref @a.re
// CHECK-NEXT:      %[[re:.*]] = modelica.if_expr %[[condition]] : tensor<2x!modelica.real> {
// CHECK:               %[[first:.*]] = modelica.call @C.constructor
// CHECK:               %[[second:.*]] = modelica.call @C.constructor
// CHECK-NEXT:          %[[first_re:.*]] = modelica.member %[[first]], @re
// CHECK-NEXT:          %[[second_re:.*]] = modelica.member %[[second]], @re
// CHECK-NEXT:          %[[then:.*]] = modelica.array %[[first_re]], %[[second_re]]
// CHECK-NEXT:          modelica.yield %[[then]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[u_re:.*]] = modelica.ref @u.re
// CHECK-NEXT:          %[[u_re_2:.*]] = modelica.ref @u.re
// CHECK-NEXT:          %[[else:.*]] = modelica.array %[[u_re]], %[[u_re_2]]
// CHECK-NEXT:          modelica.yield %[[else]]
// CHECK-NEXT:      }

// CHECK:           %[[array:.*]] = modelica.array_for (%[[i:.*]] in %{{.*}} : tensor<2x!modelica.int>) -> tensor<2x!modelica.object<@C>> {
// CHECK-NEXT:          %[[a_re:.*]] = modelica.ref @a.re
// CHECK-NEXT:          %[[element_re:.*]] = modelica.subscript %[[a_re]][%[[i]]]
// CHECK-NEXT:          %[[a_im:.*]] = modelica.ref @a.im
// CHECK-NEXT:          %[[element_im:.*]] = modelica.subscript %[[a_im]][%[[i]]]
// CHECK-NEXT:          %[[element:.*]] = modelica.call @C.constructor(%[[element_re]], %[[element_im]])
// CHECK-NEXT:          modelica.yield %[[element]]
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.call @first(%[[array]])

modelica.model @M {
    modelica.instance @u : !modelica.object<@C> {
        modelica.variable input @re : !modelica.real
        modelica.variable input @im : !modelica.real
    }
    modelica.instance @a : tensor<2x!modelica.object<@C>> {
        modelica.variable @re : !modelica.real
        modelica.variable @im : !modelica.real
    }
    modelica.variable @s : !modelica.real
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @a : tensor<2x!modelica.object<@C>>
            %1 = modelica.time : !modelica.real
            %2 = modelica.constant #modelica<int 1> : !modelica.int
            %3 = modelica.lt %1, %2 : (!modelica.real, !modelica.int) -> !modelica.bool
            %4 = modelica.if_expr %3 : tensor<2x!modelica.object<@C>> {
                %5 = modelica.constant #modelica<int 1> : !modelica.int
                %6 = modelica.constant #modelica<int 2> : !modelica.int
                %7 = modelica.call @C.constructor(%5, %6) : (!modelica.int, !modelica.int) -> !modelica.object<@C>
                %8 = modelica.constant #modelica<int 3> : !modelica.int
                %9 = modelica.constant #modelica<int 4> : !modelica.int
                %10 = modelica.call @C.constructor(%8, %9) : (!modelica.int, !modelica.int) -> !modelica.object<@C>
                %11 = modelica.array %7, %10 : (!modelica.object<@C>, !modelica.object<@C>) -> tensor<2x!modelica.object<@C>>
                modelica.yield %11 : tensor<2x!modelica.object<@C>>
            } else {
                %5 = modelica.ref @u : !modelica.object<@C>
                %6 = modelica.ref @u : !modelica.object<@C>
                %7 = modelica.array %5, %6 : (!modelica.object<@C>, !modelica.object<@C>) -> tensor<2x!modelica.object<@C>>
                modelica.yield %7 : tensor<2x!modelica.object<@C>>
            }
            %lhs = modelica.equation_side %0 : tuple<tensor<2x!modelica.object<@C>>>
            %rhs = modelica.equation_side %4 : tuple<tensor<2x!modelica.object<@C>>>
            modelica.equation_sides %lhs, %rhs : tuple<tensor<2x!modelica.object<@C>>>, tuple<tensor<2x!modelica.object<@C>>>
        }
        modelica.equation {
            %0 = modelica.ref @s : !modelica.real
            %1 = modelica.ref @a : tensor<2x!modelica.object<@C>>
            %2 = modelica.call @first(%1) : (tensor<2x!modelica.object<@C>>) -> !modelica.real
            %lhs = modelica.equation_side %0 : tuple<!modelica.real>
            %rhs = modelica.equation_side %2 : tuple<!modelica.real>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
        }
    }
}
modelica.record @C constructor @C.constructor {
    modelica.variable @re : !modelica.real
    modelica.variable @im : !modelica.real
}
modelica.function @C.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @re : !modelica.real
    modelica.variable input @im : !modelica.real
    modelica.variable output @result : !modelica.object<@C>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@C>
            %1 = modelica.member %0, @re : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @re : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@C>
            %1 = modelica.member %0, @im : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @im : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
    }
}
modelica.function @first {
    modelica.variable input @c : tensor<?x!modelica.object<@C>>
    modelica.variable output @s : !modelica.real
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @s : !modelica.real
            %1 = modelica.ref @c : tensor<?x!modelica.object<@C>>
            %2 = modelica.constant #modelica<int 0> : !modelica.int
            %3 = modelica.subscript %1[%2] : (tensor<?x!modelica.object<@C>>, !modelica.int) -> !modelica.object<@C>
            %4 = modelica.member %3, @re : (!modelica.object<@C>) -> !modelica.real
            modelica.assignment_sides %0 = %4 : !modelica.real = !modelica.real
        }
    }
}
