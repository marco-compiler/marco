// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: The arrays of records within records used as values are created element
// COM: by element from the elements of the arrays of their components.
// COM:
// COM: record C
// COM:   Real re;
// COM:   Real im;
// COM: end C;
// COM: record S
// COM:   C cs[2];
// COM: end S;
// COM: function first
// COM:   input C c[:];
// COM:   output Real r;
// COM: algorithm
// COM:   r := c[1].re;
// COM: end first;
// COM: function g
// COM:   input S s;
// COM:   output Real r;
// COM: algorithm
// COM:   r := first(s.cs);
// COM: end g;

// CHECK:       bmodelica.function @g {
// CHECK:           %[[s:.*]] = bmodelica.variable.get @s
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant 0 : index
// CHECK-NEXT:      %[[re:.*]] = bmodelica.component_get %[[s]], @cs.re
// CHECK-NEXT:      %[[first_re:.*]] = bmodelica.tensor.extract %[[re]][%[[zero]]]
// CHECK-NEXT:      %[[im:.*]] = bmodelica.component_get %[[s]], @cs.im
// CHECK-NEXT:      %[[first_im:.*]] = bmodelica.tensor.extract %[[im]][%[[zero]]]
// CHECK-NEXT:      %[[first:.*]] = bmodelica.record_create %[[first_re]], %[[first_im]]
// CHECK:           %[[second:.*]] = bmodelica.record_create
// CHECK-NEXT:      %[[array:.*]] = bmodelica.tensor.from_elements %[[first]], %[[second]] : !bmodelica<record @C>, !bmodelica<record @C> -> tensor<2x!bmodelica<record @C>>
// CHECK-NEXT:      bmodelica.call @first(%[[array]])

modelica.model @M {
    modelica.variable @s.cs.re : tensor<2x!modelica.real>
    modelica.variable @s.cs.im : tensor<2x!modelica.real>
    modelica.variable @r : !modelica.real
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @r : !modelica.real
            %1 = modelica.constant #modelica<int 0> : !modelica.int
            %2 = modelica.constant #modelica<int 1> : !modelica.int
            %3 = modelica.range %1 to %2 : (!modelica.int, !modelica.int) -> tensor<2x!modelica.int>
            %4 = modelica.array_for (%arg0 in %3 : tensor<2x!modelica.int>) -> tensor<2x!modelica.object<@C>> {
                %7 = modelica.ref @s.cs.re : tensor<2x!modelica.real>
                %8 = modelica.subscript %7[%arg0] : (tensor<2x!modelica.real>, !modelica.int) -> !modelica.real
                %9 = modelica.ref @s.cs.im : tensor<2x!modelica.real>
                %10 = modelica.subscript %9[%arg0] : (tensor<2x!modelica.real>, !modelica.int) -> !modelica.real
                %11 = modelica.call @C.constructor(%8, %10) : (!modelica.real, !modelica.real) -> !modelica.object<@C>
                modelica.yield %11 : !modelica.object<@C>
            }
            %5 = modelica.call @S.constructor(%4) : (tensor<2x!modelica.object<@C>>) -> !modelica.object<@S>
            %6 = modelica.call @g(%5) : (!modelica.object<@S>) -> !modelica.real
            %lhs = modelica.equation_side %0 : tuple<!modelica.real>
            %rhs = modelica.equation_side %6 : tuple<!modelica.real>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real>, tuple<!modelica.real>
        }
    }
}
modelica.record @S constructor @S.constructor {
    modelica.variable @cs : tensor<2x!modelica.object<@C>>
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
modelica.function @S.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @cs : tensor<2x!modelica.object<@C>>
    modelica.variable output @result : !modelica.object<@S>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@S>
            %1 = modelica.member %0, @cs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@C>>
            %2 = modelica.ref @cs : tensor<2x!modelica.object<@C>>
            modelica.assignment_sides %1 = %2 : tensor<2x!modelica.object<@C>> = tensor<2x!modelica.object<@C>>
        }
    }
}
modelica.function @g {
    modelica.variable input @s : !modelica.object<@S>
    modelica.variable output @r : !modelica.real
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @r : !modelica.real
            %1 = modelica.ref @s : !modelica.object<@S>
            %2 = modelica.member %1, @cs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@C>>
            %3 = modelica.call @first(%2) : (tensor<2x!modelica.object<@C>>) -> !modelica.real
            modelica.assignment_sides %0 = %3 : !modelica.real = !modelica.real
        }
    }
}
modelica.function @first {
    modelica.variable input @c : tensor<?x!modelica.object<@C>>
    modelica.variable output @r : !modelica.real
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @r : !modelica.real
            %1 = modelica.ref @c : tensor<?x!modelica.object<@C>>
            %2 = modelica.constant #modelica<int 0> : !modelica.int
            %3 = modelica.subscript %1[%2] : (tensor<?x!modelica.object<@C>>, !modelica.int) -> !modelica.object<@C>
            %4 = modelica.member %3, @re : (!modelica.object<@C>) -> !modelica.real
            modelica.assignment_sides %0 = %4 : !modelica.real = !modelica.real
        }
    }
}
