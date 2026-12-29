// RUN: marco -v -c --model=M --modelica-path=%t.first "--modelica-path=%t second" -o %t.o %s 2>&1 | FileCheck %s

// COM: The directories are forwarded to the frontend in the given order.

// CHECK: -mc1
// CHECK-SAME: --modelica-path={{[^ ]*}}.first "--modelica-path={{[^"]*}} second"

model M
    Real x = 1;
end M;
