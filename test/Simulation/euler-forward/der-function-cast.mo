// RUN: marco %s --model=DerFunctionCast --solver=euler-forward -O0 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.5 --precision=4 | FileCheck %s
// RUN: marco %s --model=DerFunctionCast --solver=euler-forward -O2 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.5 --precision=4 | FileCheck %s

// COM: The first iteration is given by an argument, and is thus subject to a
// COM: conversion that can't be computed at compile time.

// CHECK: "time","z"
// CHECK-NEXT: 0.0000,0.0000
// CHECK-NEXT: 0.5000,4.5000
// CHECK-NEXT: 1.0000,9.0000

function foo
    input Real T;
    input Integer n;
    output Real y;
algorithm
    y := 0;

    for i in n:4 loop
        y := y + i * T;
    end for;
end foo;

function bar = der(foo, T);

model DerFunctionCast
    Real z(start = 0, fixed = true);
equation
    der(z) = bar(3.0, 2);
end DerFunctionCast;
