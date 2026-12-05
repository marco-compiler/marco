// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: The operators applied to operator records are the functions of their
// COM: overloaded operators, the operands that are not records being converted
// COM: by the overloaded constructors, and arrays of operator records are
// COM: operated element by element.

// CHECK: "time","a.im","a.re","b.im","b.re","c.im","c.re","d.im","d.re","e.im[1]","e.im[2]","e.re[1]","e.re[2]","f"
// CHECK-NEXT: 0.000000,2.000000,1.000000,0.000000,3.000000,4.000000,2.000000,-2.000000,-1.000000,2.000000,2.000000,4.000000,4.000000,1.000000
// CHECK-NEXT: 0.500000,2.000000,1.000000,0.000000,3.000000,4.000000,2.000000,-2.000000,2.000000,2.000000,2.000000,4.000000,4.000000,1.000000
// CHECK-NEXT: 1.000000,2.000000,1.000000,0.000000,3.000000,4.000000,2.000000,-2.000000,5.000000,2.000000,2.000000,4.000000,4.000000,1.000000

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

    encapsulated operator function '*'
        import Cx;
        input Cx a;
        input Cx b;
        output Cx c;
    algorithm
        c := Cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
    end '*';

    encapsulated operator function '=='
        import Cx;
        input Cx a;
        input Cx b;
        output Boolean r;
    algorithm
        r := a.re == b.re and a.im == b.im;
    end '==';
end Cx;

model Test
    Cx a = Cx(1, 2);
    Cx b = Cx(3);
    Cx c = a * b - a;
    Cx d = -a + 2 * b * time;
    Cx e[2] = {a, b} + {b, a};
    Real f = if a == Cx(1, 2) then 1 else 0;
end Test;
