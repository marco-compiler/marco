// RUN: echo "function f input Real a; output Real b; algorithm b := a; end f;" > %t.functions.bmo
// RUN: echo "model B Real z; equation z = 1; end B;" > %t.model.bmo
// RUN: marco -mc1 -emit-llvm --model=M -o - %s %t.functions.bmo | FileCheck %s --check-prefix=MODELICA
// RUN: marco -mc1 -emit-llvm --model=B -o - %s %t.model.bmo | FileCheck %s --check-prefix=BASE
// RUN: not marco -mc1 -emit-llvm --model=M -o - %s %t.model.bmo 2>&1 | FileCheck %s --check-prefix=TWO

// COM: The languages can be mixed, as long as a single model is left once the
// COM: module is in Base Modelica.

// MODELICA: c"M\00"
// BASE: c"B\00"
// TWO: only one model can be compiled

model M
    Real x;
equation
    x = 1;
end M;
