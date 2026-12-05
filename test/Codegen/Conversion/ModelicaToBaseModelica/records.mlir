// RUN: marco-opt %s --convert-modelica-to-bmodelica | FileCheck %s

// COM: The instantiated records become Base Modelica records, whose components
// COM: are the primitive elements, the records nested within records being
// COM: flattened into them, with components named after their dotted paths. The
// COM: constructors create the records from the values of their elements, the
// COM: members of record values become component accesses, and records are
// COM: selected element by element.
// COM:
// COM: record P
// COM:   Real x;
// COM:   Real y;
// COM: end P;
// COM: record S
// COM:   P p;
// COM:   Real w;
// COM: end S;
// COM: function shift
// COM:   input S s;
// COM:   input Real d;
// COM:   output S r;
// COM: algorithm
// COM:   r := s;
// COM:   r.p.x := s.p.x + d;
// COM: end shift;
// COM: model M
// COM:   S a;
// COM:   S b;
// COM: equation
// COM:   a = if time < 1 then S(P(1, 2), 3) else S(P(4, 5), 6);
// COM:   b = shift(a, time);
// COM: end M;

// CHECK-LABEL: bmodelica.model @M
// CHECK:           bmodelica.equation {
// CHECK:               %[[condition:.*]] = bmodelica.lt
// CHECK:               %[[then:.*]] = bmodelica.call @S.constructor
// CHECK:               %[[else:.*]] = bmodelica.call @S.constructor
// CHECK-NEXT:          %[[then_px:.*]] = bmodelica.component_get %[[then]], @p.x
// CHECK-NEXT:          %[[else_px:.*]] = bmodelica.component_get %[[else]], @p.x
// CHECK-NEXT:          %[[px:.*]] = bmodelica.select (%[[condition]] : !bmodelica.bool), (%[[then_px]] : !bmodelica.real), (%[[else_px]] : !bmodelica.real)
// CHECK:               %[[py:.*]] = bmodelica.select
// CHECK:               %[[w:.*]] = bmodelica.select
// CHECK-NEXT:          %[[record:.*]] = bmodelica.record_create %[[px]], %[[py]], %[[w]] : !bmodelica.real, !bmodelica.real, !bmodelica.real -> !bmodelica<record @S>
// CHECK-NEXT:          %{{.*}} = bmodelica.component_get %[[record]], @p.x

// CHECK:       bmodelica.record @S {
// CHECK-NEXT:      bmodelica.variable @p.x : !bmodelica.variable<!bmodelica.real>
// CHECK-NEXT:      bmodelica.variable @p.y : !bmodelica.variable<!bmodelica.real>
// CHECK-NEXT:      bmodelica.variable @w : !bmodelica.variable<!bmodelica.real>
// CHECK-NEXT:  }

// CHECK:       bmodelica.function @S.constructor attributes {inline = true} {
// CHECK-NEXT:      bmodelica.variable @p : !bmodelica.variable<!bmodelica<record @P>, input>
// CHECK-NEXT:      bmodelica.variable @w : !bmodelica.variable<!bmodelica.real, input>
// CHECK-NEXT:      bmodelica.variable @result : !bmodelica.variable<!bmodelica<record @S>, output>
// CHECK-NEXT:      bmodelica.algorithm {
// CHECK-NEXT:          %[[p:.*]] = bmodelica.variable.get @p
// CHECK-NEXT:          %[[x:.*]] = bmodelica.component_get %[[p]], @x
// CHECK-NEXT:          %[[y:.*]] = bmodelica.component_get %[[p]], @y
// CHECK-NEXT:          %[[w:.*]] = bmodelica.variable.get @w
// CHECK-NEXT:          %[[record:.*]] = bmodelica.record_create %[[x]], %[[y]], %[[w]]
// CHECK-NEXT:          bmodelica.variable.set @result, %[[record]]
// CHECK-NEXT:      }
// CHECK-NEXT:  }

// CHECK:       bmodelica.function @shift {
// CHECK:           bmodelica.variable.set @r
// CHECK-NEXT:      %[[s:.*]] = bmodelica.variable.get @s
// CHECK-NEXT:      %[[x:.*]] = bmodelica.component_get %[[s]], @p.x
// CHECK-NEXT:      %[[d:.*]] = bmodelica.variable.get @d
// CHECK-NEXT:      %[[sum:.*]] = bmodelica.add %[[x]], %[[d]]
// CHECK-NEXT:      bmodelica.variable_component_set @r::@p.x, %[[sum]] : !bmodelica.real

modelica.model @M {
    modelica.variable @a.p.x : !modelica.real
    modelica.variable @a.p.y : !modelica.real
    modelica.variable @a.w : !modelica.real
    modelica.variable @b.p.x : !modelica.real
    modelica.variable @b.p.y : !modelica.real
    modelica.variable @b.w : !modelica.real
    modelica.equations {
        modelica.equation {
            %0 = modelica.time : !modelica.real
            %1 = modelica.constant #modelica<int 1> : !modelica.int
            %2 = modelica.lt %0, %1 : (!modelica.real, !modelica.int) -> !modelica.bool
            %3 = modelica.if_expr %2 : !modelica.object<@S> {
                %11 = modelica.constant #modelica<int 1> : !modelica.int
                %12 = modelica.constant #modelica<int 2> : !modelica.int
                %13 = modelica.call @P.constructor(%11, %12) : (!modelica.int, !modelica.int) -> !modelica.object<@P>
                %14 = modelica.constant #modelica<int 3> : !modelica.int
                %15 = modelica.call @S.constructor(%13, %14) : (!modelica.object<@P>, !modelica.int) -> !modelica.object<@S>
                modelica.yield %15 : !modelica.object<@S>
            } else {
                %11 = modelica.constant #modelica<int 4> : !modelica.int
                %12 = modelica.constant #modelica<int 5> : !modelica.int
                %13 = modelica.call @P.constructor(%11, %12) : (!modelica.int, !modelica.int) -> !modelica.object<@P>
                %14 = modelica.constant #modelica<int 6> : !modelica.int
                %15 = modelica.call @S.constructor(%13, %14) : (!modelica.object<@P>, !modelica.int) -> !modelica.object<@S>
                modelica.yield %15 : !modelica.object<@S>
            }
            %4 = modelica.member %3, @p : (!modelica.object<@S>) -> !modelica.object<@P>
            %5 = modelica.member %4, @x : (!modelica.object<@P>) -> !modelica.real
            %6 = modelica.ref @a.p.x : !modelica.real
            %7 = modelica.member %4, @y : (!modelica.object<@P>) -> !modelica.real
            %8 = modelica.ref @a.p.y : !modelica.real
            %9 = modelica.member %3, @w : (!modelica.object<@S>) -> !modelica.real
            %10 = modelica.ref @a.w : !modelica.real
            %lhs = modelica.equation_side %6, %8, %10 : tuple<!modelica.real, !modelica.real, !modelica.real>
            %rhs = modelica.equation_side %5, %7, %9 : tuple<!modelica.real, !modelica.real, !modelica.real>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real, !modelica.real, !modelica.real>, tuple<!modelica.real, !modelica.real, !modelica.real>
        }
        modelica.equation {
            %0 = modelica.ref @a.p.x : !modelica.real
            %1 = modelica.ref @a.p.y : !modelica.real
            %2 = modelica.call @P.constructor(%0, %1) : (!modelica.real, !modelica.real) -> !modelica.object<@P>
            %3 = modelica.ref @a.w : !modelica.real
            %4 = modelica.call @S.constructor(%2, %3) : (!modelica.object<@P>, !modelica.real) -> !modelica.object<@S>
            %5 = modelica.time : !modelica.real
            %6 = modelica.call @shift(%4, %5) : (!modelica.object<@S>, !modelica.real) -> !modelica.object<@S>
            %7 = modelica.member %6, @p : (!modelica.object<@S>) -> !modelica.object<@P>
            %8 = modelica.member %7, @x : (!modelica.object<@P>) -> !modelica.real
            %9 = modelica.ref @b.p.x : !modelica.real
            %10 = modelica.member %7, @y : (!modelica.object<@P>) -> !modelica.real
            %11 = modelica.ref @b.p.y : !modelica.real
            %12 = modelica.member %6, @w : (!modelica.object<@S>) -> !modelica.real
            %13 = modelica.ref @b.w : !modelica.real
            %lhs = modelica.equation_side %9, %11, %13 : tuple<!modelica.real, !modelica.real, !modelica.real>
            %rhs = modelica.equation_side %8, %10, %12 : tuple<!modelica.real, !modelica.real, !modelica.real>
            modelica.equation_sides %lhs, %rhs : tuple<!modelica.real, !modelica.real, !modelica.real>, tuple<!modelica.real, !modelica.real, !modelica.real>
        }
    }
}
modelica.record @S constructor @S.constructor {
    modelica.variable @p : !modelica.object<@P>
    modelica.variable @w : !modelica.real
}
modelica.record @P constructor @P.constructor {
    modelica.variable @x : !modelica.real
    modelica.variable @y : !modelica.real
}
modelica.function @P.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @x : !modelica.real
    modelica.variable input @y : !modelica.real
    modelica.variable output @result : !modelica.object<@P>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@P>
            %1 = modelica.member %0, @x : (!modelica.object<@P>) -> !modelica.real
            %2 = modelica.ref @x : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@P>
            %1 = modelica.member %0, @y : (!modelica.object<@P>) -> !modelica.real
            %2 = modelica.ref @y : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
    }
}
modelica.function @S.constructor attributes {annotation = {Inline = true}} {
    modelica.variable input @p : !modelica.object<@P>
    modelica.variable input @w : !modelica.real
    modelica.variable output @result : !modelica.object<@S>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@S>
            %1 = modelica.member %0, @p : (!modelica.object<@S>) -> !modelica.object<@P>
            %2 = modelica.ref @p : !modelica.object<@P>
            modelica.assignment_sides %1 = %2 : !modelica.object<@P> = !modelica.object<@P>
        }
        modelica.assignment {
            %0 = modelica.ref @result : !modelica.object<@S>
            %1 = modelica.member %0, @w : (!modelica.object<@S>) -> !modelica.real
            %2 = modelica.ref @w : !modelica.real
            modelica.assignment_sides %1 = %2 : !modelica.real = !modelica.real
        }
    }
}
modelica.function @shift {
    modelica.variable input @s : !modelica.object<@S>
    modelica.variable input @d : !modelica.real
    modelica.variable output @r : !modelica.object<@S>
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @r : !modelica.object<@S>
            %1 = modelica.ref @s : !modelica.object<@S>
            modelica.assignment_sides %0 = %1 : !modelica.object<@S> = !modelica.object<@S>
        }
        modelica.assignment {
            %0 = modelica.ref @r : !modelica.object<@S>
            %1 = modelica.member %0, @p : (!modelica.object<@S>) -> !modelica.object<@P>
            %2 = modelica.member %1, @x : (!modelica.object<@P>) -> !modelica.real
            %3 = modelica.ref @s : !modelica.object<@S>
            %4 = modelica.member %3, @p : (!modelica.object<@S>) -> !modelica.object<@P>
            %5 = modelica.member %4, @x : (!modelica.object<@P>) -> !modelica.real
            %6 = modelica.ref @d : !modelica.real
            %7 = modelica.add %5, %6 : (!modelica.real, !modelica.real) -> !modelica.real
            modelica.assignment_sides %2 = %7 : !modelica.real = !modelica.real
        }
    }
}
