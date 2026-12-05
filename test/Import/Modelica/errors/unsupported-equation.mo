// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/when.mo 2>&1 | FileCheck %s --check-prefix=WHEN

// COM: A when-equation must be closed by 'end when'.

// WHEN: error: {{.*}}expected 'when', but found 'if'

//--- when.mo
model M
    Real x;
equation
    when time > 1 then x = 1; end if;
end M;
