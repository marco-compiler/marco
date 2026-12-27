// RUN: marco %s --model=SliceArgument --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=1 | FileCheck %s

// COM: The subscripts within the inlined functions refer to the elements of
// COM: the slices given as arguments.

// CHECK: "y1","y2[1]","y2[2]","y2[3]","y2[4]","y3[1]","y3[2]"
// CHECK-NEXT: 40.0,31.0,32.0,33.0,34.0,33.0,34.0
// CHECK-EMPTY:

function second
    input Real a[:];
    output Real y;
algorithm
    y := a[2];
    annotation(Inline = true);
end second;

function secondRow
    input Real a[:, :];
    output Real y[size(a, 2)];
algorithm
    y := a[2];
    annotation(Inline = true);
end secondRow;

function secondRowLastColumns
    input Real a[:, :];
    output Real y[2];
algorithm
    y := a[2, 3:4];
    annotation(Inline = true);
end secondRowLastColumns;

model SliceArgument
    Real x[5] = {10, 20, 30, 40, 50};
    Real M[5, 4] = {{11, 12, 13, 14}, {21, 22, 23, 24}, {31, 32, 33, 34}, {41, 42, 43, 44}, {51, 52, 53, 54}};
    Real y1;
    Real y2[4];
    Real y3[2];
equation
    y1 = second(x[3:5]);
    y2 = secondRow(M[2:4]);
    y3 = secondRowLastColumns(M[2:4]);
end SliceArgument;
