// RUN: marco-opt %s --split-input-file --function-unwrap | FileCheck %s

// COM: The attributes are kept, and the functions they refer to are renamed.

// CHECK:       bmodelica.function @M_f attributes {derivative = #bmodelica<func_der "M_df", 1>, inline = true, inverse = #bmodelica.inverse<0: M_finv(1)>}
// CHECK:       bmodelica.function @M_df
// CHECK:       bmodelica.function @M_finv

bmodelica.model @M {
    bmodelica.function @f attributes {derivative = #bmodelica<func_der "df", 1>, inverse = #bmodelica.inverse<0: finv(1)>, inline = true} {
        bmodelica.variable @x : !bmodelica.variable<!bmodelica.real, input>
        bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>
    }

    bmodelica.function @df {
    }

    bmodelica.function @finv {
    }
}

// -----

// COM: The names are resolved in the enclosing scopes.

// CHECK:       bmodelica.function @df
// CHECK:       bmodelica.function @M_f attributes {derivative = #bmodelica<func_der "df", 1>}
// CHECK:       bmodelica.function @M_g attributes {derivative = #bmodelica<func_der "M_dg", 1>}
// CHECK:       bmodelica.function @M_dg

bmodelica.function @df {
}

bmodelica.model @M {
    bmodelica.function @f attributes {derivative = #bmodelica<func_der "df", 1>} {
    }

    bmodelica.function @g attributes {derivative = #bmodelica<func_der "dg", 1>} {
    }

    bmodelica.function @dg {
    }
}

// -----

// COM: The references follow the renaming of the functions whose new name
// COM: clashes with an existing one.

// CHECK:       bmodelica.function @M_dg {
// CHECK:       bmodelica.function @M_g attributes {derivative = #bmodelica<func_der "M_dg_0", 1>, inverse = #bmodelica.inverse<0: M_dg_0(1)>}
// CHECK:       bmodelica.function @M_dg_0

bmodelica.function @M_dg {
}

bmodelica.model @M {
    bmodelica.function @g attributes {derivative = #bmodelica<func_der "dg", 1>, inverse = #bmodelica.inverse<0: dg(1)>} {
    }

    bmodelica.function @dg {
    }
}
