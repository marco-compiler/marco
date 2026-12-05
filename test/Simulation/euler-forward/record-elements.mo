// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: The final and protected elements of records are not inputs of their
// COM: constructors, the elements of records can be modified within functions,
// COM: records can extend other records, and functions can have multiple
// COM: outputs including records.

// CHECK: "time","b.x","d.x","d.y","e.x","e.y","r.a","r.b","r.c","r.p","s.a","s.b","s.c","s.p","t","v.n","v.x[1]","v.x[2]","y"
// CHECK-NEXT: 0.000000,1.000000,1.000000,2.000000,1.000000,2.000000,3.000000,6.000000,9.000000,12.000000,4.000000,8.000000,12.000000,16.000000,3.000000,2.000000,1.000000,2.000000,0.000000
// CHECK-NEXT: 0.500000,1.000000,1.000000,2.000000,1.500000,3.000000,3.000000,6.000000,9.000000,12.000000,4.000000,8.000000,12.000000,16.000000,3.000000,2.000000,1.000000,2.000000,1.000000
// CHECK-NEXT: 1.000000,1.000000,1.000000,2.000000,2.000000,4.000000,3.000000,6.000000,9.000000,12.000000,4.000000,8.000000,12.000000,16.000000,3.000000,2.000000,1.000000,2.000000,2.000000

record R
    Real a;
    final Real b = 2 * a;
    Real c = 3 * a;
protected
    Real p = 4 * a;
end R;

record B
    Real x;
end B;

record E
    extends B;
    Real y;
end E;

record D = E;

record V
    parameter Integer n = 2;
    Real x[n];
end V;

function f
    input Real x;
    input E e = E(1, 2);
    output E r;
    output Real y;
protected
    E m(x = x, y = 2 * x);
algorithm
    r := E(m.x + e.x, m.y + e.y);
    y := 2 * x;
end f;

function total
    input V v;
    output Real s;
algorithm
    s := sum(v.x);
end total;

model Test
    R r = R(3);
    R s(a = 4);
    D d = D(1, 2);
    B b = d;
    E e;
    Real y;
    V v(x = {1, 2});
    Real t = total(v);
equation
    (e, y) = f(time);
end Test;
