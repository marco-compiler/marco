// RUN: not marco -mc1 -emit-llvm --model=M -o - %s 2>&1 | FileCheck %s

// COM: The declaration equations of the variables of a function can't depend on
// COM: each other.

// CHECK: [[@LINE+6]]:{{[0-9]+}}: error: the default values of 'a' and 'b' depend on each other

function f
  input Real x;
  output Real y;
protected
  Real a = b + x;
  Real b = a;
algorithm
  y := a;
end f;

model M
  Real y;
equation
  y = f(time);
end M;
