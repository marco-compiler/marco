// RUN: marco %s --model=Reductions --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=1 --precision=2 | FileCheck %s

// COM: Reductions and slices having a single element, multiple iterators,
// COM: steps, negative values or no elements.

// CHECK: "time","empty","m[1,1]","m[1,2]","m[1,3]","m[2,1]","m[2,2]","m[2,3]","maximum","one","s[1]","s[2]","s[3]","s[4]","slice","stepped","strided","two","x[1]","x[2]","x[3]","x[4]"
// CHECK-NEXT: 0.00,7.00,0.00,0.00,0.00,0.00,0.00,0.00,-1.00,0.00,1.00,1.00,1.00,1.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00
// CHECK-NEXT: 1.00,7.00,11.00,12.00,13.00,21.00,22.00,23.00,-2.00,3.00,2.00,3.00,4.00,5.00,3.00,4.00,4.00,102.00,1.00,2.00,3.00,4.00

model Reductions
  Real one;
  Real two;
  Real stepped;
  Real maximum;
  Real slice;
  Real strided;
  Real empty;
  Real[4] x;
  Real[2, 3] m;
  Real[4] s(each start = 1, each fixed = true);
equation
  one = sum(x[i] for i in 3:3);
  two = sum(m[i, j] for i in 1:2, j in 1:3);
  stepped = sum(x[i] for i in 1:2:4);
  maximum = max(-x[i] - 1 for i in 1:4);
  slice = sum(x[3:3]);
  strided = sum(x[1:2:4]);
  empty = 7 + sum(s[i] for i in 3:2:2);

  for i in 1:4 loop
    x[i] = i * time;
    der(s[i]) = i;
  end for;

  for i in 1:2 loop
    for j in 1:3 loop
      m[i, j] = (10 * i + j) * time;
    end for;
  end for;
end Reductions;
