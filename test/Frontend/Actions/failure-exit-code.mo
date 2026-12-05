// RUN: not marco -mc1 -emit-llvm --model=Missing -o - %s 2>&1 | FileCheck %s

// COM: The errors without a location must make the compilation fail.

// CHECK: error: the model 'Missing' has not been found

model M
end M;
