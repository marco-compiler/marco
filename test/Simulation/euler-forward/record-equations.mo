// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: The equations and the assignments of records are equations and
// COM: assignments of their elements, also between records of different classes
// COM: having the same elements.

// CHECK: "time","a.im","a.re","b.im[1]","b.im[2]","b.re[1]","b.re[2]","c.im","c.re","d.im","d.re"
// CHECK-NEXT: 0.000000,2.000000,1.000000,0.000000,0.000000,1.000000,2.000000,1.000000,0.000000,2.000000,1.000000
// CHECK-NEXT: 0.500000,4.000000,3.000000,0.500000,1.000000,1.000000,2.000000,1.000000,0.500000,4.000000,3.000000
// CHECK-NEXT: 1.000000,4.000000,3.000000,1.000000,2.000000,1.000000,2.000000,1.000000,1.000000,4.000000,3.000000

record C
    Real re;
    Real im;
end C;

record D
    Real re;
    Real im;
end D;

model Test
    C a;
    C b[2];
    C c;
    D d;
equation
    a = if time < 0.5 then C(1, 2) else C(3, 4);
    for i in 1:2 loop
        b[i] = C(i, i * time);
    end for;
    d = a;
algorithm
    c := C(time, 1);
end Test;
