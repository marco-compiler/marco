// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/time.mo 2>&1 | FileCheck %s --check-prefix=TIME
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/message.mo 2>&1 | FileCheck %s --check-prefix=MESSAGE
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/when.mo 2>&1 | FileCheck %s --check-prefix=WHEN

// TIME: error: {{.*}}'time' can't be assigned
// MESSAGE: error: {{.*}}'modelica.assert' op message must be a String scalar
// WHEN: error: {{.*}}expected 'then', but found 'loop'

//--- time.mo
model M
    Real x;
algorithm
    time := 1;
end M;

//--- message.mo
model M
    Real x;
algorithm
    assert(x > 0, x);
end M;

//--- when.mo
model M
    Real x;
algorithm
    when time > 1 loop x := 1; end when;
end M;
