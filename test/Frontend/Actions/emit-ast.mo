// RUN: marco -mc1 -emit-ast -o - %s | FileCheck %s

// COM: Modelica sources are parsed by the Modelica parser, which keeps the
// COM: packages and supports the specialized classes that don't exist in Base
// COM: Modelica.

// CHECK-DAG: "restriction": "connector"
// CHECK-DAG: "restriction": "package"
// CHECK-DAG: "name": "P"
// CHECK-DAG: "kind": "stored_definition"

within;

package P
    connector C
        Real v;
        flow Real i;
    end C;
end P;
