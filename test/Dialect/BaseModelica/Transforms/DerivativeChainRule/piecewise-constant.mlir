// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// CHECK-LABEL: @ceil_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK:           bmodelica.variable.set @y, %[[zero]]
// CHECK-NEXT:  }

bmodelica.function @ceil_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.ceil %0 : !bmodelica.real -> !bmodelica.real
        %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}

// -----

// CHECK-LABEL: @div_trunc_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK:           bmodelica.variable.set @y, %[[zero]]
// CHECK-NEXT:  }

bmodelica.function @div_trunc_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_z : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.variable.get @z : !bmodelica.real
        %2 = bmodelica.div_trunc %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
        %3 = bmodelica.der %2 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %3 : !bmodelica.real
    }
}

// -----

// CHECK-LABEL: @floor_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK:           bmodelica.variable.set @y, %[[zero]]
// CHECK-NEXT:  }

bmodelica.function @floor_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.floor %0 : !bmodelica.real -> !bmodelica.real
        %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}

// -----

// CHECK-LABEL: @integer_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK:           bmodelica.variable.set @y, %[[zero]]
// CHECK-NEXT:  }

bmodelica.function @integer_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.integer %0 : !bmodelica.real -> !bmodelica.int
        %2 = bmodelica.der %1 : !bmodelica.int -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}

// -----

// CHECK-LABEL: @sign_der
// CHECK:       bmodelica.algorithm {
// CHECK-NEXT:      %[[zero:.*]] = bmodelica.constant #bmodelica<real 0.000000e+00>
// CHECK:           bmodelica.variable.set @y, %[[zero]]
// CHECK-NEXT:  }

bmodelica.function @sign_der {
    bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : !bmodelica.real
        %1 = bmodelica.sign %0 : !bmodelica.real -> !bmodelica.int
        %2 = bmodelica.der %1 : !bmodelica.int -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}
