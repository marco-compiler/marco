Using OpenModelica to produce Base Modelica code
===============================================

Besides Modelica, MARCO accepts [Base Modelica](https://github.com/modelica/ModelicaSpecification/tree/MCP/0031/RationaleMCP/0031) code, given as `.bmo` files.
Models using features that MARCO doesn't support yet can thus be flattened by the front end of the [OpenModelica](https://openmodelica.org/) compiler (`omc`), whose output is then compiled by MARCO:

```bash
omc SimpleFirstOrder.mo +i=SimpleFirstOrder --baseModelica --newBackend -d=evaluateAllParameters,arrayConnect > SimpleFirstOrder.bmo
./marco.py SimpleFirstOrder.bmo -o simulation --model=SimpleFirstOrder --solver=euler-forward
```

The `+i` flag selects the model to be flattened.

Output format
-------------
MARCO expects an array-preserving flat output.
The format is inspired as much as possible by the upcoming Base Modelica standard, see
[MCP 0031](https://github.com/modelica/ModelicaSpecification/tree/MCP/0031/RationaleMCP/0031), which is
however currently limited to fully scalarized flat output.
Some extensions are then introduced to handle non-scalarized arrays.

Evaluation of the parameters
----------------------------
By default, the OMC front end does not evaluate the parameters, so they can be handled by the generated code
and changed at runtime without the need of recompiling the model. However, this typically introduces some overhead
and prevents some code optimization. If the aim is to run the models as fast as possible, the reference performance
is the one obtained by evaluating all parameters at compile time. This is easily achieved by setting the
`-d=evaluateAllParameters` compiler flag in OMC, which causes the front end to automatically evaluate all parameters,
including parameters depending on other parameters, generating a flat code that only contains literal parameter values.

Later on this could be improved by leaving out some parameters that could be changed at runtime, in case one wants to
perform, e.g., sensitivity or parameter optimization studies.

Full set of compiler flags
--------------------------
Array based models:
```
--baseModelica --newBackend -d=evaluateAllParameters,arrayConnect
```
Automatic vectorization of models with many scalar instances of the same components:
```
--baseModelica --newBackend -d=mergeComponents,evaluateAllParameters,arrayConnect
```
If one wants the OMC front end to also do function inlining and flatten record definitions and record equations, add the `--frontendInline` flag.

Explanations
------------
- [`--baseModelica`](https://openmodelica.org/doc/OpenModelicaUsersGuide/latest/omchelptext.html#omcflag-basemodelica)
  Enables the Base Modelica output (see [MCP 0031](https://github.com/modelica/ModelicaSpecification/tree/MCP/0031/RationaleMCP/0031)).
- [`--newBackend`](https://openmodelica.org/doc/OpenModelicaUsersGuide/latest/omchelptext.html#omcflag-newbackend)
  Disables the scalarization pass in the OMC front end.
- [`-d=mergeComponents`](https://openmodelica.org/doc/OpenModelicaUsersGuide/latest/omchelptext.html#omcflag-debug-mergecomponents)
  Merges instances of the same model with the same type of modifications into arrays.
- [`-d=evaluateAllParameters`](https://openmodelica.org/doc/OpenModelicaUsersGuide/latest/omchelptext.html#omcflag-debug-evaluateallparameters)
  Evaluates all parameters in the front end and produces literal values only for parameter modifiers.
