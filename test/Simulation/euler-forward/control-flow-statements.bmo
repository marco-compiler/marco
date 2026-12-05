// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=1 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=1 | FileCheck %s

// COM: Loops, break and return statements can be nested within any statement,
// COM: and what follows break and return statements is unreachable.

// CHECK: "time","branches","broken","returned","unreachable"
// CHECK-NEXT: 0.0,6.0,6.0,4.0,1.0
// CHECK-NEXT: 1.0,7.0,6.0,4.0,1.0

function loopInBranch
  input Real a;
  output Real b;
algorithm
  b := 0;
  if a < 1 then
    for i in 1:3 loop
      b := b + i;
    end for;
  else
    b := 7;
  end if;
end loopInBranch;

function whileWithBreak
  input Real a;
  output Real b;
protected
  Integer n;
algorithm
  b := 0;
  n := 0;
  while n < 9 loop
    n := n + 1;
    if n > 3 then
      break;
    end if;
    b := b + n;
  end while;
end whileWithBreak;

function returnInBranch
  input Real a;
  output Real b;
algorithm
  b := 4;
  if a >= 0 then
    return;
    b := 50;
  end if;
  b := 100;
end returnInBranch;

function statementAfterBreak
  input Real a;
  output Real b;
algorithm
  b := 0;
  while a >= 0 loop
    b := b + 1;
    break;
    b := 50;
  end while;
end statementAfterBreak;

model Test
  Real branches;
  Real broken;
  Real returned;
  Real unreachable;
equation
  branches = loopInBranch(time);
  broken = whileWithBreak(time);
  returned = returnInBranch(time);
  unreachable = statementAfterBreak(time);
end Test;
