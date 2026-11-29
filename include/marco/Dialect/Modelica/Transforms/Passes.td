#ifndef MARCO_DIALECT_MODELICA_TRANSFORMS_PASSES_TD
#define MARCO_DIALECT_MODELICA_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"
include "mlir/Rewrite/PassUtil.td"

def InstantiationPass : Pass<"modelica-instantiation", "mlir::ModuleOp">
{
    let summary = "Instantiate a model.";

    let description = [{
        Build the instance tree of the given class, and
        replace the class-level operations with a `modelica.model` and the
        `modelica.function` operations of the functions it calls.

        Instantiation consists of the following steps:
        - expands the extends-clauses and the short class definitions;
        - merges the modifications, the outer ones overriding the inner ones,
          and splits the ones applied to arrays of
          instances;
        - applies the redeclarations, including class-extends ones;
        - resolves the names according to the lookup rules of the language,
          turning component references into absolute paths, and replacing
          package constants with their values;
        - evaluates the structural parameters: array dimensions, conditions
          of conditional components, and the ranges and
          conditions of the for- and if-equations containing
          connect-equations;
        - resolves outer elements to the corresponding inner ones,
          adding the missing inner ones at the top level;
        - determines whether the connectors of connect-equations are inside
          or outside.
    }];

    let options = [
        Option<"modelName", "model", "std::string", "",
               "Dotted name of the class to be instantiated">
    ];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

def ConnectionExpansionPass
    : Pass<"modelica-connection-expansion", "mlir::ModuleOp">
{
    let summary = "Replace connect-equations with connection equations.";

    let description = [{
        Build the connection sets of the instantiated models and replace the
        connect-equations with the equations they imply: equalities of the
        potential variables and zero-sum equations of the flow variables,
        unconnected flow variables being set to zero.

        The connection sets are computed on index sets, by means of a graph
        whose vertices are the primitive variables of the connectors and whose
        edges are the families of connections given by the connect-equations,
        with their indices as affine functions of the iterators of the
        enclosing for-equations. The equations are emitted as for-equations
        over the ranges of the resulting index sets. When many elements of an
        array belong to the same connection set, the zero-sum equation has
        one term for each of them.
    }];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

def FlatteningPass : Pass<"modelica-flattening", "mlir::ModuleOp">
{
    let summary = "Flatten the instance tree of the models.";

    let description = [{
        Replace the instance tree of the models with their primitive variables.
        Each variable is named after its dotted path, and its dimensions are
        the ones of the enclosing arrays of instances followed by its own ones.
        The component references are updated accordingly, and the modifications
        of the variables are extended to the whole arrays.
    }];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

def EquationExpansionPass
    : Pass<"modelica-equation-expansion", "mlir::ModuleOp">
{
    let summary = "Expand the equations whose structure is known at compile "
                  "time.";

    let description = [{
        Expand the for-equations and the if-equations of the models according
        to the values known at compile time, that is the literals and the
        values of the parameters and constants given by their bindings.

        The if-equations whose condition can be evaluated are replaced by the
        equations of the selected branch.

        The for-equations whose iteration range can't be evaluated are
        reported as errors, and the ones with an empty range are removed.
        The other ones are unrolled, replacing the induction variable with its
        values, if the values are not an arithmetic progression, or if the
        iteration range or the condition of an if-equation nested within the
        for-equation depend on the induction variable. Otherwise, the iteration
        range is replaced by its value: a range with positive step for Integer
        induction variables, and a constant vector for the other ones.

        The for-equations nested within if-equations whose condition can't be
        evaluated are left unchanged.
    }];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

def IfEquationToExpressionPass
    : Pass<"modelica-if-equation-to-expression", "mlir::ModuleOp">
{
    let summary = "Replace the if-equations with equations having "
                  "if-expressions as sides.";

    let description = [{
        Replace each if-equation of the models with the equations obtained by
        merging the equations of its branches pairwise. Each side of a merged
        equation is an if-expression selecting the side of the equation of
        the branch being active. The values of both branches are computed
        within the merged equation.

        The branches must have the same number of equations, and the merged
        equations must have the same number of values on each side. The
        if-equations nested within the branches are merged first, while the
        other kinds of equations within the branches, such as for-equations
        and assertions, are reported as errors.

        The if-equations whose condition is known at compile time are expected
        to have been replaced by their selected branch beforehand.
    }];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

def ConversionPreparationPass
    : Pass<"modelica-conversion-preparation", "mlir::ModuleOp">
{
    let summary = "Remove what has no counterpart in Base Modelica.";

    let description = [{
        Remove the operations that are not converted to Base Modelica, so that
        the conversion doesn't need to support them:

        - the assertions within the equations of the models, which are
          reported as warnings;
        - the functions that are not called, directly or indirectly, by the
          models, not considering the String variables of the models, which
          are not converted;
        - the other classes, except for the models and the records having a
          constructor, such as the classes from which the models have been
          instantiated.
    }];

    let dependentDialects = ["mlir::modelica::ModelicaDialect"];
}

#endif // MARCO_DIALECT_MODELICA_TRANSFORMS_PASSES_TD
