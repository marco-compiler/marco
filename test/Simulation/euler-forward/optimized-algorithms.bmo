// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=6 | FileCheck %s
// RUN: marco %s -O3 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=6 | FileCheck %s

// COM: The optimizations must not merge the reads of variables across
// COM: assignments, nor move them out of the loops assigning the variables. The
// COM: timeout is for loops that don't terminate anymore.

// CHECK: "time","accumulated","arrayElement","counted","reassigned"
// CHECK-NEXT: 0.000000,11.000000,6.000000,15.000000,6.000000

function fAccumulated
    input Real a;
    output Real b;
algorithm
    b := 0;
    b := b + 1;
    b := b + 10;
end fAccumulated;

function fArrayElement
    input Real a;
    output Real b;
protected
    Real[2] v;
algorithm
    v[1] := 0;
    v[2] := 2;

    for i in 1:3 loop
        v[1] := v[1] + v[2];
    end for;

    b := v[1];
end fArrayElement;

function fCounted
    input Real a;
    output Real b;
algorithm
    b := 0;

    for i in 1:5 loop
        b := b + i;
    end for;
end fCounted;

function fReassigned
    input Real a;
    output Real b;
protected
    Integer m;
algorithm
    b := 0;
    m := 4;
    b := b + m;
    m := 2;
    b := b + m;
end fReassigned;

model Test
    Real accumulated;
    Real arrayElement;
    Real counted;
    Real reassigned;
equation
    accumulated = fAccumulated(time);
    arrayElement = fArrayElement(time);
    counted = fCounted(time);
    reassigned = fReassigned(time);
end Test;
