// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: Arrays of records can be passed to and returned by functions, selected,
// COM: filled, modified with 'each', and be elements of records.

// CHECK: "time","a.im[1]","a.im[2]","a.im[3]","a.re[1]","a.re[2]","a.re[3]","b.im[1]","b.im[2]","b.re[1]","b.re[2]","c.im[1]","c.im[2]","c.re[1]","c.re[2]","d.im[1]","d.im[2]","d.im[3]","d.re[1]","d.re[2]","d.re[3]","e.im[1]","e.im[2]","e.im[3]","e.re[1]","e.re[2]","e.re[3]","f.cs.im[1]","f.cs.im[2]","f.cs.re[1]","f.cs.re[2]","s1","s2"
// CHECK-NEXT: 0.000000,0.000000,0.000000,0.000000,1.000000,2.000000,3.000000,1.000000,2.000000,0.000000,0.000000,2.000000,4.000000,1.000000,3.000000,2.000000,2.000000,2.000000,1.000000,1.000000,1.000000,1.000000,2.000000,3.000000,1.000000,1.000000,1.000000,2.000000,4.000000,1.000000,3.000000,6.000000,2.000000
// CHECK-NEXT: 0.500000,0.000000,0.000000,0.000000,1.000000,2.000000,3.000000,1.000000,2.000000,0.500000,1.000000,6.000000,8.000000,5.000000,7.000000,2.000000,2.000000,2.000000,1.000000,1.000000,1.000000,1.000000,2.000000,3.000000,1.000000,1.000000,1.000000,2.000000,4.000000,1.000000,3.000000,6.000000,3.500000
// CHECK-NEXT: 1.000000,0.000000,0.000000,0.000000,1.000000,2.000000,3.000000,1.000000,2.000000,1.000000,2.000000,6.000000,8.000000,5.000000,7.000000,2.000000,2.000000,2.000000,1.000000,1.000000,1.000000,1.000000,2.000000,3.000000,1.000000,1.000000,1.000000,2.000000,4.000000,1.000000,3.000000,6.000000,5.000000

record C
    Real re;
    Real im;
end C;

record S
    C cs[2];
end S;

function sumre
    input C c[:];
    output Real s;
algorithm
    s := 0;
    for i in 1:size(c, 1) loop
        s := s + c[i].re;
    end for;
end sumre;

function mk
    input Real t;
    output C c[2];
algorithm
    c[1] := C(t, 1);
    c[2] := C(2 * t, 2);
end mk;

function local
    input Real t;
    output Real s;
protected
    C cs[2];
algorithm
    for i in 1:2 loop
        cs[i] := C(i * t, i);
    end for;
    s := cs[1].re + cs[2].re + cs[2].im;
end local;

model Test
    C a[3] = {C(1, 0), C(2, 0), C(3, 0)};
    Real s1 = sumre(a);
    C b[2];
    C c[2];
    C d[3] = fill(C(1, 2), 3);
    C e[3](each re = 1, im = {1, 2, 3});
    S f = S({C(1, 2), C(3, 4)});
    Real s2 = local(time);
equation
    b = mk(time);
    c = if time < 0.5 then {C(1, 2), C(3, 4)} else {C(5, 6), C(7, 8)};
end Test;
