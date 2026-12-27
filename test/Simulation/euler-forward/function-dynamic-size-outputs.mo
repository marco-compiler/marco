// RUN: marco %s --model=DynamicSizeOutputs --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0.1 --time-step=0.1 --precision=3 | FileCheck %s

// COM: Functions whose outputs have sizes depending on the inputs.

// CHECK: "time","a[1,1]","a[1,2]","a[1,3]","a[2,1]","a[2,2]","a[2,3]","f[1]","f[2]","f[3]","r[1,1]","r[1,2]","r[1,3]","r[2,1]","r[2,2]","r[2,3]","s[1]","s[2]"
// CHECK-NEXT: 0.000,1.000,2.000,3.000,4.000,5.000,6.000,2.500,2.500,2.500,1.000,9.000,3.000,4.000,9.000,6.000,6.000,15.000

function filled
    input Integer n;
    input Real c;
    output Real r[n];
algorithm
    r := fill(c, n);
end filled;

function rowSums
    input Real m[:, :];
    output Real s[size(m, 1)];
algorithm
    for i in 1:size(m, 1) loop
        s[i] := sum(m[i, :]);
    end for;
end rowSums;

function setColumn
    input Real m[:, :];
    input Real c;
    output Real r[size(m, 1), size(m, 2)];
algorithm
    r := m;
    r[:, 2] := fill(c, size(m, 1));
end setColumn;

model DynamicSizeOutputs
    parameter Real a[2, 3] = {{1, 2, 3}, {4, 5, 6}};
    Real f[3];
    Real s[2];
    Real r[2, 3];
equation
    f = filled(3, 2.5);
    s = rowSums(a);
    r = setColumn(a, 9);
end DynamicSizeOutputs;
