// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: Functions can have records as inputs and outputs, and assign their
// COM: elements, also of nested records.

// CHECK: "time","a.im","a.re","b.im","b.re","c.im","c.re","s.p.x","s.p.y","s.w[1]","s.w[2]","t","u.p.x","u.p.y","u.w[1]","u.w[2]"
// CHECK-NEXT: 0.000000,2.000000,1.000000,4.000000,3.000000,10.000000,-5.000000,1.000000,2.000000,3.000000,4.000000,10.000000,1.000000,2.000000,3.000000,4.000000
// CHECK-NEXT: 0.500000,2.000000,1.000000,4.000000,3.000000,10.000000,-5.000000,1.000000,2.000000,3.000000,4.000000,10.500000,1.500000,2.000000,3.000000,4.000000
// CHECK-NEXT: 1.000000,2.000000,1.000000,4.000000,3.000000,10.000000,-5.000000,1.000000,2.000000,3.000000,4.000000,11.000000,2.000000,2.000000,3.000000,4.000000

record C
    Real re;
    Real im;
end C;

record P
    Real x;
    Real y;
end P;

record S
    P p;
    Real w[2];
end S;

function mul
    input C x;
    input C y;
    output C z;
algorithm
    z.re := x.re * y.re - x.im * y.im;
    z.im := x.re * y.im + x.im * y.re;
end mul;

function shift
    input S s;
    input Real d;
    output S r;
algorithm
    r := s;
    r.p.x := s.p.x + d;
end shift;

function total
    input S s;
    output Real t;
algorithm
    t := s.p.x + s.p.y + s.w[1] + s.w[2];
end total;

model Test
    C a = C(1, 2);
    C b = C(3, 4);
    C c;
    S s = S(P(1, 2), {3, 4});
    S u;
    Real t;
equation
    c = mul(a, b);
    u = shift(s, time);
    t = total(u);
end Test;
