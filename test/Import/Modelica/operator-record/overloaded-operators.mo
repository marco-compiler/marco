// RUN: marco -mc1 -emit-mlir-modelica -o - %s | FileCheck %s

// COM: The operators applied to operator records are calls to the functions of
// COM: their overloaded operators, chosen according to the operands. The
// COM: operands that are not records are converted by the overloaded
// COM: constructors, which are also called by the record constructor calls, and
// COM: arrays of operator records are operated element by element.

// CHECK-LABEL: modelica.model @M

// CHECK:       modelica.component @b
// CHECK:           modelica.call @Cx::@"'constructor'"::@fromReal(%{{.*}}) : (!modelica.int) -> !modelica.object<@Cx>

// CHECK:       modelica.component @c
// CHECK:           %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:      %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:      modelica.call @Cx::@"'+'"(%[[a]], %[[b]]) : (!modelica.object<@Cx>, !modelica.object<@Cx>) -> !modelica.object<@Cx>

// CHECK:       modelica.component @d
// CHECK:           %[[a:.*]] = modelica.ref @a
// CHECK-NEXT:      modelica.call @Cx::@"'-'"::@negate(%[[a]])

// CHECK:       modelica.component @e
// CHECK:           %[[two:.*]] = modelica.constant #modelica<int 2>
// CHECK-NEXT:      %[[b:.*]] = modelica.ref @b
// CHECK-NEXT:      %[[converted:.*]] = modelica.call @Cx::@"'constructor'"::@fromReal(%[[two]])
// CHECK-NEXT:      modelica.call @Cx::@"'-'"::@subtract(%[[converted]], %[[b]])

// CHECK:       modelica.component @g
// CHECK:           modelica.array_for (%{{.*}} in %{{.*}} : tensor<2x!modelica.int>) -> tensor<2x!modelica.object<@Cx>>
// CHECK:               %[[x:.*]] = modelica.subscript
// CHECK:               %[[y:.*]] = modelica.subscript
// CHECK:               %[[sum:.*]] = modelica.call @Cx::@"'+'"(%[[x]], %[[y]])
// CHECK-NEXT:          modelica.yield %[[sum]]
// CHECK-NEXT:      }

operator record Cx
    Real re;
    Real im;

    encapsulated operator 'constructor'
        import Cx;

        function fromReal
            input Real re;
            input Real im = 0;
            output Cx result(re = re, im = im);
        algorithm
        end fromReal;
    end 'constructor';

    encapsulated operator function '+'
        import Cx;
        input Cx a;
        input Cx b;
        output Cx c;
    algorithm
        c := Cx(a.re + b.re, a.im + b.im);
    end '+';

    encapsulated operator '-'
        import Cx;

        function negate
            input Cx a;
            output Cx c;
        algorithm
            c := Cx(-a.re, -a.im);
        end negate;

        function subtract
            input Cx a;
            input Cx b;
            output Cx c;
        algorithm
            c := Cx(a.re - b.re, a.im - b.im);
        end subtract;
    end '-';
end Cx;

model M
    Cx a = Cx(1, 2);
    Cx b = Cx(3);
    Cx c = a + b;
    Cx d = -a;
    Cx e = 2 - b;
    Cx f[2] = {a, b};
    Cx g[2] = f + f;
end M;
