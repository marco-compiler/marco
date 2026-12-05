// RUN: env MALLOC_PERTURB_=165 marco-opt %s --modelica-connection-expansion | FileCheck %s

// COM: Connections of many distinct signals, making the map of the elements of
// COM: the connectors grow while a connect-equation is being processed. The
// COM: freed memory is overwritten, so that dangling references are detected.

// CHECK-LABEL: modelica.model @ManySignals
// CHECK-NOT: modelica.connect
// CHECK-COUNT-24: modelica.equation_sides
// CHECK-NOT: modelica.equation_sides

module {
  modelica.model @ManySignals {
    modelica.variable @a0 : !modelica.real
    modelica.variable @b0 : !modelica.real
    modelica.variable @a1 : !modelica.real
    modelica.variable @b1 : !modelica.real
    modelica.variable @a2 : !modelica.real
    modelica.variable @b2 : !modelica.real
    modelica.variable @a3 : !modelica.real
    modelica.variable @b3 : !modelica.real
    modelica.variable @a4 : !modelica.real
    modelica.variable @b4 : !modelica.real
    modelica.variable @a5 : !modelica.real
    modelica.variable @b5 : !modelica.real
    modelica.variable @a6 : !modelica.real
    modelica.variable @b6 : !modelica.real
    modelica.variable @a7 : !modelica.real
    modelica.variable @b7 : !modelica.real
    modelica.variable @a8 : !modelica.real
    modelica.variable @b8 : !modelica.real
    modelica.variable @a9 : !modelica.real
    modelica.variable @b9 : !modelica.real
    modelica.variable @a10 : !modelica.real
    modelica.variable @b10 : !modelica.real
    modelica.variable @a11 : !modelica.real
    modelica.variable @b11 : !modelica.real
    modelica.variable @a12 : !modelica.real
    modelica.variable @b12 : !modelica.real
    modelica.variable @a13 : !modelica.real
    modelica.variable @b13 : !modelica.real
    modelica.variable @a14 : !modelica.real
    modelica.variable @b14 : !modelica.real
    modelica.variable @a15 : !modelica.real
    modelica.variable @b15 : !modelica.real
    modelica.variable @a16 : !modelica.real
    modelica.variable @b16 : !modelica.real
    modelica.variable @a17 : !modelica.real
    modelica.variable @b17 : !modelica.real
    modelica.variable @a18 : !modelica.real
    modelica.variable @b18 : !modelica.real
    modelica.variable @a19 : !modelica.real
    modelica.variable @b19 : !modelica.real
    modelica.variable @a20 : !modelica.real
    modelica.variable @b20 : !modelica.real
    modelica.variable @a21 : !modelica.real
    modelica.variable @b21 : !modelica.real
    modelica.variable @a22 : !modelica.real
    modelica.variable @b22 : !modelica.real
    modelica.variable @a23 : !modelica.real
    modelica.variable @b23 : !modelica.real
    modelica.equations {
      modelica.connect {
        %0 = modelica.ref @a0 : !modelica.real
        %1 = modelica.ref @b0 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a1 : !modelica.real
        %1 = modelica.ref @b1 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a2 : !modelica.real
        %1 = modelica.ref @b2 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a3 : !modelica.real
        %1 = modelica.ref @b3 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a4 : !modelica.real
        %1 = modelica.ref @b4 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a5 : !modelica.real
        %1 = modelica.ref @b5 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a6 : !modelica.real
        %1 = modelica.ref @b6 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a7 : !modelica.real
        %1 = modelica.ref @b7 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a8 : !modelica.real
        %1 = modelica.ref @b8 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a9 : !modelica.real
        %1 = modelica.ref @b9 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a10 : !modelica.real
        %1 = modelica.ref @b10 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a11 : !modelica.real
        %1 = modelica.ref @b11 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a12 : !modelica.real
        %1 = modelica.ref @b12 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a13 : !modelica.real
        %1 = modelica.ref @b13 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a14 : !modelica.real
        %1 = modelica.ref @b14 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a15 : !modelica.real
        %1 = modelica.ref @b15 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a16 : !modelica.real
        %1 = modelica.ref @b16 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a17 : !modelica.real
        %1 = modelica.ref @b17 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a18 : !modelica.real
        %1 = modelica.ref @b18 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a19 : !modelica.real
        %1 = modelica.ref @b19 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a20 : !modelica.real
        %1 = modelica.ref @b20 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a21 : !modelica.real
        %1 = modelica.ref @b21 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a22 : !modelica.real
        %1 = modelica.ref @b22 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
      modelica.connect {
        %0 = modelica.ref @a23 : !modelica.real
        %1 = modelica.ref @b23 : !modelica.real
        modelica.yield %0, %1 : !modelica.real, !modelica.real
      }
    }
  }
}
