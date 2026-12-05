// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: The declaration equations of records give the values of their elements,
// COM: unless modified outside of the records, and the arguments of the record
// COM: constructors can be named or have default values.

// CHECK: "time","a.im","a.re","b.im","b.re","c.im","c.re","d.im","d.re","e.im[1]","e.im[2]","e.re[1]","e.re[2]","f.im","f.re","s.p.x","s.p.y","s.w","t.p.x","t.p.y","t.w"
// CHECK-NEXT: 0.000000,2.000000,1.000000,4.000000,3.000000,0.000000,5.000000,7.000000,6.000000,2.000000,4.000000,1.000000,3.000000,9.000000,8.000000,1.000000,2.000000,3.000000,1.000000,2.000000,3.000000
// CHECK-NEXT: 0.500000,2.000000,1.000000,4.000000,3.000000,0.000000,5.000000,7.000000,6.000000,2.000000,4.000000,1.000000,3.000000,9.000000,8.000000,1.000000,2.000000,3.000000,1.000000,2.000000,3.000000
// CHECK-NEXT: 1.000000,2.000000,1.000000,4.000000,3.000000,0.000000,5.000000,7.000000,6.000000,2.000000,4.000000,1.000000,3.000000,9.000000,8.000000,1.000000,2.000000,3.000000,1.000000,2.000000,3.000000

record C
    Real re;
    Real im = 0;
end C;

record P
    Real x;
    Real y;
end P;

record S
    P p;
    Real w;
end S;

model Test
    C a = C(1, 2);
    C b = C(im = 4, re = 3);
    C c = C(5);
    C d(im = 7) = C(6);
    C e[2] = {C(1, 2), C(3, 4)};
    parameter C f = C(8, 9);
    S s = S(P(1, 2), 3);
    S t = s;
end Test;
