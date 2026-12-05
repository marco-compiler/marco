// RUN: marco-opt %s --modelica-instantiation=model=M | FileCheck %s

// COM: The records used as types are instantiated as top-level
// COM: 'modelica.record' operations, containing the variables of their
// COM: elements, together with their constructor functions, whose inputs are
// COM: the elements of the record. The declaration equation of a record gives
// COM: the values of its elements, unless modified outside of the record. The
// COM: components of functions can be records.
// COM:
// COM: record C
// COM:   Real re;
// COM:   Real im = 0;
// COM: end C;
// COM: function conj
// COM:   input C x;
// COM:   output C y;
// COM: algorithm
// COM:   y.re := x.re;
// COM:   y.im := -x.im;
// COM: end conj;
// COM: model M
// COM:   C a = C(1, 2);
// COM:   C b(im = 7) = C(3);
// COM:   C c;
// COM: equation
// COM:   c = conj(a);
// COM: end M;

// CHECK:       modelica.model @M {
// CHECK-NEXT:      modelica.instance @a : !modelica.object<@C> {
// CHECK-NEXT:          modelica.variable @re : !modelica.real {
// CHECK-NEXT:              %[[one:.*]] = modelica.constant #modelica<int 1>
// CHECK-NEXT:              %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:              %[[a:.*]] = modelica.call @C.constructor(%[[one]], %[[two]]) : (!modelica.int, !modelica.int) -> !modelica.object<@C>
// CHECK-NEXT:              %[[re:.*]] = modelica.member %[[a]], @re
// CHECK-NEXT:              modelica.bind %[[re]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.variable @im : !modelica.real {
// CHECK:                   %[[a:.*]] = modelica.call @C.constructor
// CHECK-NEXT:              %[[im:.*]] = modelica.member %[[a]], @im
// CHECK-NEXT:              modelica.bind %[[im]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.instance @b : !modelica.object<@C> {
// CHECK-NEXT:          modelica.variable @re : !modelica.real {
// CHECK:                   modelica.member %{{.*}}, @re
// CHECK:               }
// CHECK-NEXT:          modelica.variable @im : !modelica.real {
// CHECK-NEXT:              %[[seven:.*]] = modelica.constant #modelica<int 7>
// CHECK-NEXT:              modelica.bind %[[seven]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK-NEXT:      modelica.instance @c : !modelica.object<@C> {
// CHECK-NEXT:          modelica.variable @re : !modelica.real
// CHECK-NEXT:          modelica.variable @im : !modelica.real {
// CHECK-NEXT:              %[[zero:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:              modelica.bind %[[zero]]
// CHECK-NEXT:          }
// CHECK-NEXT:      }
// CHECK:           %[[c:.*]] = modelica.ref @c : !modelica.object<@C>
// CHECK-NEXT:      %[[a:.*]] = modelica.ref @a : !modelica.object<@C>
// CHECK-NEXT:      %[[conj:.*]] = modelica.call @conj(%[[a]]) : (!modelica.object<@C>) -> !modelica.object<@C>
// CHECK-NEXT:      %[[LHS_SIDE:.*]] = modelica.equation_side %[[c]]
// CHECK-NEXT:      %[[RHS_SIDE:.*]] = modelica.equation_side %[[conj]]
// CHECK-NEXT:      modelica.equation_sides %[[LHS_SIDE]], %[[RHS_SIDE]]

// CHECK:       modelica.record @C constructor @C.constructor {
// CHECK-NEXT:      modelica.variable @re : !modelica.real
// CHECK-NEXT:      modelica.variable @im : !modelica.real {
// CHECK-NEXT:          %[[zero:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:          modelica.bind %[[zero]]
// CHECK-NEXT:      }
// CHECK-NEXT:  }

// CHECK:       modelica.function @C.constructor attributes {annotation = {Inline = true}} {
// CHECK-NEXT:      modelica.variable input @re : !modelica.real
// CHECK-NEXT:      modelica.variable input @im : !modelica.real {
// CHECK:           }
// CHECK-NEXT:      modelica.variable output @result : !modelica.object<@C>
// CHECK-NEXT:      modelica.algorithm {
// CHECK-NEXT:          modelica.assignment {
// CHECK-NEXT:              %[[result:.*]] = modelica.ref @result
// CHECK-NEXT:              %[[element:.*]] = modelica.member %[[result]], @re
// CHECK-NEXT:              %[[value:.*]] = modelica.ref @re
// CHECK-NEXT:              modelica.assignment_sides %[[element]] = %[[value]]
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.assignment {
// CHECK:                   modelica.member %{{.*}}, @im
// CHECK:               }
// CHECK-NEXT:      }
// CHECK-NEXT:  }

// CHECK:       modelica.function @conj {
// CHECK-NEXT:      modelica.variable input @x : !modelica.object<@C>
// CHECK-NEXT:      modelica.variable output @y : !modelica.object<@C>

modelica.record @C {
    modelica.component @re : @Real -> !modelica.real
    modelica.component @im : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<int 0> : !modelica.int
        modelica.bind %0 : !modelica.int
    }
}
modelica.function @conj {
    modelica.component input @x : @C -> !modelica.object<@C>
    modelica.component output @y : @C -> !modelica.object<@C>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.object<@C>
            %1 = modelica.member %0, @re : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @x : !modelica.object<@C>
            %3 = modelica.member %2, @re : (!modelica.object<@C>) -> !modelica.real
            modelica.assignment_sides %1 = %3 : !modelica.real = !modelica.real
        }
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.object<@C>
            %1 = modelica.member %0, @im : (!modelica.object<@C>) -> !modelica.real
            %2 = modelica.ref @x : !modelica.object<@C>
            %3 = modelica.member %2, @im : (!modelica.object<@C>) -> !modelica.real
            %4 = modelica.neg %3 : (!modelica.real) -> !modelica.real
            modelica.assignment_sides %1 = %4 : !modelica.real = !modelica.real
        }
    }
}
modelica.model @M {
    modelica.component @a : @C -> !modelica.object<@C> {
        %0 = modelica.constant #modelica<int 1> : !modelica.int
        %1 = modelica.constant #modelica<int 2> : !modelica.int
        %2 = modelica.call @C(%0, %1) : (!modelica.int, !modelica.int) -> !modelica.object<@C>
        modelica.bind %2 : !modelica.object<@C>
    }
    modelica.component @b : @C -> !modelica.object<@C> {
        modelica.modify @im {
            %2 = modelica.constant #modelica<int 7> : !modelica.int
            modelica.bind %2 : !modelica.int
        }
        %0 = modelica.constant #modelica<int 3> : !modelica.int
        %1 = modelica.call @C(%0) : (!modelica.int) -> !modelica.object<@C>
        modelica.bind %1 : !modelica.object<@C>
    }
    modelica.component @c : @C -> !modelica.object<@C>
    modelica.equations {
        modelica.equation {
            %0 = modelica.ref @c : !modelica.object<@C>
            %1 = modelica.ref @a : !modelica.object<@C>
            %2 = modelica.call @conj(%1) : (!modelica.object<@C>) -> !modelica.object<@C>
            %lhs = modelica.equation_side %0 : tuple<!modelica.object<@C>>
            %rhs = modelica.equation_side %2 : tuple<!modelica.object<@C>>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.object<@C>>, tuple<!modelica.object<@C>>
        }
    }
}
