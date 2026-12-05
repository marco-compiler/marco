// RUN: marco-opt %s --modelica-instantiation=model=M | FileCheck %s

// COM: The final elements with a declaration equation and the protected
// COM: elements of records are not inputs of their constructors. The elements
// COM: of arrays of records within records get the elements of the declaration
// COM: equation of the enclosing record, and the records of functions with
// COM: modified elements are built by the constructor with the modifications as
// COM: named arguments.
// COM:
// COM: record R
// COM:   Real a;
// COM:   final Real b = 2 * a;
// COM: protected
// COM:   Real p = 3 * a;
// COM: end R;
// COM: record S
// COM:   R rs[2];
// COM: end S;
// COM: function f
// COM:   input Real x;
// COM:   output Real y;
// COM: protected
// COM:   R r(a = x);
// COM: algorithm
// COM:   y := r.b;
// COM: end f;
// COM: model M
// COM:   S s = S({R(1), R(2)});
// COM:   Real y = f(time);
// COM: end M;

// CHECK:       modelica.instance @s : !modelica.object<@S> {
// CHECK-NEXT:      modelica.instance @rs : tensor<2x!modelica.object<@R>> {
// CHECK-NEXT:          modelica.variable @a : !modelica.real {
// CHECK-NEXT:          ^bb0(%[[i:.*]]: !modelica.int):
// CHECK:                   %[[s:.*]] = modelica.call @S.constructor
// CHECK-NEXT:              %[[rs:.*]] = modelica.member %[[s]], @rs : (!modelica.object<@S>) -> tensor<2x!modelica.object<@R>>
// CHECK-NEXT:              %[[a:.*]] = modelica.member %[[rs]], @a : (tensor<2x!modelica.object<@R>>) -> tensor<2x!modelica.real>
// CHECK-NEXT:              %[[element:.*]] = modelica.subscript %[[a]][%[[i]]]
// CHECK-NEXT:              modelica.bind %[[element]] : !modelica.real

// CHECK:       modelica.function @R.constructor attributes {annotation = {Inline = true}} {
// CHECK-NEXT:      modelica.variable input @a : !modelica.real
// CHECK-NEXT:      modelica.variable protected @b : !modelica.real {
// CHECK:           modelica.variable protected @p : !modelica.real {
// CHECK:           modelica.variable output @result : !modelica.object<@R>

// CHECK:       modelica.function @f {
// CHECK:           modelica.variable protected @r : !modelica.object<@R> {
// CHECK-NEXT:          %[[x:.*]] = modelica.ref @x
// CHECK-NEXT:          %[[r:.*]] = modelica.call @R.constructor(@a = %[[x]])
// CHECK-NEXT:          modelica.bind %[[r]]

modelica.record @R {
    modelica.component @a : @Real -> !modelica.real
    modelica.component final @b : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<int 2> : !modelica.int
        %1 = modelica.ref @a : !modelica.real
        %2 = modelica.mul %0, %1 : (!modelica.int, !modelica.real) -> !modelica.real
        modelica.bind %2 : !modelica.real
    }
    modelica.component protected @p : @Real -> !modelica.real {
        %0 = modelica.constant #modelica<int 3> : !modelica.int
        %1 = modelica.ref @a : !modelica.real
        %2 = modelica.mul %0, %1 : (!modelica.int, !modelica.real) -> !modelica.real
        modelica.bind %2 : !modelica.real
    }
}
modelica.record @S {
    modelica.component @rs : @R -> tensor<2x!modelica.object<@R>> dims [2]
}
modelica.function @f {
    modelica.component input @x : @Real -> !modelica.real
    modelica.component output @y : @Real -> !modelica.real
    modelica.component protected @r : @R -> !modelica.object<@R> {
        modelica.modify @a {
            %0 = modelica.ref @x : !modelica.real
            modelica.bind %0 : !modelica.real
        }
    }
    modelica.algorithm {
        modelica.assignment {
            %0 = modelica.ref @y : !modelica.real
            %1 = modelica.ref @r : !modelica.object<@R>
            %2 = modelica.member %1, @b : (!modelica.object<@R>) -> !modelica.real
            modelica.assignment_sides %0 = %2 : !modelica.real = !modelica.real
        }
    }
}
modelica.model @M {
    modelica.component @s : @S -> !modelica.object<@S> {
        %0 = modelica.constant #modelica<int 1> : !modelica.int
        %1 = modelica.call @R(%0) : (!modelica.int) -> !modelica.object<@R>
        %2 = modelica.constant #modelica<int 2> : !modelica.int
        %3 = modelica.call @R(%2) : (!modelica.int) -> !modelica.object<@R>
        %4 = modelica.array %1, %3 : (!modelica.object<@R>, !modelica.object<@R>) -> tensor<2x!modelica.object<@R>>
        %5 = modelica.call @S(%4) : (tensor<2x!modelica.object<@R>>) -> !modelica.object<@S>
        modelica.bind %5 : !modelica.object<@S>
    }
    modelica.component @y : @Real -> !modelica.real {
        %0 = modelica.time : !modelica.real
        %1 = modelica.call @f(%0) : (!modelica.real) -> !modelica.real
        modelica.bind %1 : !modelica.real
    }
}
