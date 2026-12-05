// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// COM: The arrays of records within records can be used as values, both within
// COM: functions and within models.

// CHECK: "time","a","b","s.cs.im[1]","s.cs.im[2]","s.cs.re[1]","s.cs.re[2]","s.m.im[1,1]","s.m.im[1,2]","s.m.im[2,1]","s.m.im[2,2]","s.m.re[1,1]","s.m.re[1,2]","s.m.re[2,1]","s.m.re[2,2]"
// CHECK-NEXT: 0.000000,73.000000,0.000000,2.000000,4.000000,1.000000,3.000000,2.000000,4.000000,6.000000,8.000000,1.000000,3.000000,5.000000,7.000000
// CHECK-NEXT: 0.500000,73.000000,32.000000,2.000000,4.000000,1.000000,3.000000,2.000000,4.000000,6.000000,8.000000,1.000000,3.000000,5.000000,7.000000
// CHECK-NEXT: 1.000000,73.000000,64.000000,2.000000,4.000000,1.000000,3.000000,2.000000,4.000000,6.000000,8.000000,1.000000,3.000000,5.000000,7.000000

record C
    Real re;
    Real im;
end C;

record S
    C cs[2];
    C m[2, 2];
end S;

function weighted
    input C c[:];
    output Real r;
algorithm
    r := 0;
    for i in 1:size(c, 1) loop
        r := r + c[i].re + 10 * c[i].im;
    end for;
end weighted;

function corner
    input C c[:, :];
    output Real r;
algorithm
    r := c[1, 2].re + c[2, 1].im;
end corner;

function viaRecord
    input S s;
    output Real r;
algorithm
    r := weighted(s.cs) + corner(s.m);
end viaRecord;

model Test
    S s = S({C(1, 2), C(3, 4)}, {{C(1, 2), C(3, 4)}, {C(5, 6), C(7, 8)}});
    Real a = viaRecord(s);
    Real b = weighted(s.cs) * time;
end Test;
